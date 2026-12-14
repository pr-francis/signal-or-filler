"""Simulate mixed-workload policies and resample task groups within each family."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

N_ARMS = 7
RETRIEVAL_ARMS = (1, 2, 3, 4, 5, 6)
FAMILIES = ("ds1000", "control", "version_pinned")
SEEDS = tuple(range(50))
EPOCHS, K_FOLDS = 10, 5
BOOT_SEED, REPS = 20261026, 10_000
LINUCB_ALPHA = 1.0
MIN_COMPLETE = 0.98
# Thresholds for the mixed-stream comparisons
ABSTAIN_MIN, RETRIEVE_MAX = 0.80, 0.20
NI_MARGIN_PP = 0.5
TOKEN_RATIO_MAX = 0.80
ACCURACY_MIN_PP = 1.0
LEARNERS = ("keyed_ts", "linucb", "pooled_ts")          # the first is the primary policy
PRIMARY = "keyed_ts"


# learners
class KeyedTS:
    """Thompson sampling with one Beta(1, 1) pair per key and arm, as the existing CTS has per cluster.
    With one key it is the pooled learner (no key)."""

    def __init__(self, n_keys: int, rng: np.random.Generator, n_arms: int = N_ARMS):
        self.S = np.zeros((n_keys, n_arms))
        self.F = np.zeros((n_keys, n_arms))
        self.rng = rng

    def select(self, key: int) -> int:
        draws = self.rng.beta(self.S[key] + 1, self.F[key] + 1)
        best = np.flatnonzero(draws == draws.max())
        return int(best[0] if len(best) == 1 else self.rng.choice(best))

    def update(self, key: int, arm: int, reward: float) -> None:
        self.S[key, arm] += reward
        self.F[key, arm] += 1 - reward

    def seen(self, key: int) -> bool:
        return bool(self.S[key].sum() + self.F[key].sum() > 0)

    def greedy(self, key: int) -> int:
        """The arm with the highest posterior mean; ties to the lowest arm id."""
        return int(np.argmax((self.S[key] + 1) / (self.S[key] + self.F[key] + 2)))


def run_fold(R: np.ndarray, key: np.ndarray, X: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int,
             fold: int, epochs: int = EPOCHS, n_keys: int | None = None, learners: tuple = LEARNERS) -> dict:
    """One seed and one fold. Every learner sees the same shuffled order; each chooses its own arms and
    learns only from the verdicts of the arms it chose. Returns the frozen learners' held-out choices.

    A held-out request whose key no training request had is given the pooled learner's greedy arm (the
    pooled learner is the keyless Thompson sampler of the same seed and fold, fitted on the same training
    folds and never on held-out data). `fallback` marks those requests."""
    from bandits.linucb import LinUCB
    n_keys = int(key.max()) + 1 if n_keys is None else n_keys
    streams = np.random.SeedSequence([int(seed), int(fold)]).spawn(4)
    order_rng = np.random.default_rng(streams[0])
    keyed = KeyedTS(n_keys, np.random.default_rng(streams[1]))
    pooled = KeyedTS(1, np.random.default_rng(streams[2]))
    lin = LinUCB(n_arms=N_ARMS, seed=int(streams[3].generate_state(1)[0]), d=X.shape[1], alpha=LINUCB_ALPHA) \
        if "linucb" in learners else None
    for _epoch in range(epochs):
        for i in order_rng.permutation(train):
            k = int(key[i])
            a = keyed.select(k)
            keyed.update(k, a, R[i, a])
            a = pooled.select(0)
            pooled.update(0, a, R[i, a])
            if lin is not None:
                a = lin.select(X[i])
                lin.update(X[i], a, R[i, a])
    pooled_arm = pooled.greedy(0)
    out = {"keyed_ts": np.empty(len(test), dtype=np.int8), "pooled_ts": np.full(len(test), pooled_arm, dtype=np.int8),
           "fallback": np.zeros(len(test), dtype=bool)}
    for j, i in enumerate(test):
        k = int(key[i])
        if keyed.seen(k):
            out["keyed_ts"][j] = keyed.greedy(k)
        else:
            out["keyed_ts"][j], out["fallback"][j] = pooled_arm, True
    if lin is not None:
        out["linucb"] = np.array([lin.greedy(X[i]) for i in test], dtype=np.int8)
    return out


def _one_seed(args) -> dict:
    R, key, X, fold, eligible, seed, epochs, n_keys, learners = args
    n = len(fold)
    chosen = {name: np.full(n, -1, dtype=np.int8) for name in learners}
    fallback = np.zeros(n, dtype=bool)
    for f in range(K_FOLDS):
        train = np.flatnonzero(eligible & (fold != f))
        test = np.flatnonzero(eligible & (fold == f))
        if not len(test):
            continue
        got = run_fold(R, key, X, train, test, seed, f, epochs, n_keys, learners)
        for name in learners:
            chosen[name][test] = got[name]
        fallback[test] = got["fallback"]
    return {"chosen": chosen, "fallback": fallback}


def replay(R: np.ndarray, key: np.ndarray, X: np.ndarray, fold: np.ndarray, eligible: np.ndarray,
           seeds: tuple = SEEDS, epochs: int = EPOCHS, n_keys: int | None = None, learners: tuple = LEARNERS,
           workers: int = 1) -> dict:
    """The replay of section 6 over every seed and fold. `chosen[name]` has one row per seed and one column
    per request (-1 where the request is not eligible)."""
    if np.isnan(R[eligible]).any():
        raise ValueError("an eligible request lacks a verdict")
    n_keys = int(key.max()) + 1 if n_keys is None else n_keys
    jobs = [(R, key, X, fold, eligible, s, epochs, n_keys, learners) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_one_seed, jobs))
    else:
        parts = [_one_seed(j) for j in jobs]
    return {"chosen": {name: np.stack([p["chosen"][name] for p in parts]) for name in learners},
            "fallback": np.stack([p["fallback"] for p in parts]), "seeds": list(seeds), "epochs": epochs}


def policy_values(R: np.ndarray, T: np.ndarray, chosen: np.ndarray, eligible: np.ndarray) -> dict:
    """What a request got from a policy: the mean over the seeds of pass or fail, of "arm 0 was chosen" and
    of the prompt tokens of the chosen arm. `chosen` is (seeds, requests) or (requests,). NaN where the
    request is not eligible."""
    chosen = np.atleast_2d(chosen)
    n = R.shape[0]
    idx = np.flatnonzero(eligible)
    cols = chosen[:, idx].astype(int)
    if (cols < 0).any():
        raise ValueError("an eligible request has no choice")
    out = {name: np.full(n, np.nan) for name in ("pass", "abstain", "tokens")}
    out["pass"][idx] = R[idx[None, :], cols].mean(axis=0)
    out["abstain"][idx] = (cols == 0).mean(axis=0)
    out["tokens"][idx] = T[idx[None, :], cols].mean(axis=0)
    shares = np.full((n, N_ARMS), np.nan)
    for a in range(N_ARMS):
        shares[idx, a] = (cols == a).mean(axis=0)
    out["arm_share"] = shares
    return out


# comparators
def _best(R: np.ndarray, T: np.ndarray, train: np.ndarray, arms: tuple, tie_tokens: bool) -> int:
    """The arm with the most passes on the training requests. Ties go to fewer mean prompt tokens when
    `tie_tokens`, then to the lower arm id."""
    if not train.any():
        return int(arms[0])
    passes = {a: float(R[train, a].sum()) for a in arms}
    top = max(passes.values())
    tied = [a for a in arms if passes[a] == top]
    if tie_tokens:
        tokens = {a: float(T[train, a].mean()) for a in tied}
        low = min(tokens.values())
        tied = [a for a in tied if tokens[a] == low]
    return int(min(tied))


def cross_fitted(R: np.ndarray, T: np.ndarray, fold: np.ndarray, eligible: np.ndarray, arms: tuple,
                 tie_tokens: bool = False, by: np.ndarray | None = None) -> tuple[np.ndarray, list]:
    """For each fold, one arm chosen on the other folds and used for every held-out request. With `by`
    (the family of each request) the arm is chosen per family on that family's training requests."""
    chosen = np.full(len(fold), -1, dtype=np.int8)
    record = []
    for f in range(K_FOLDS):
        if by is None:
            arm = _best(R, T, eligible & (fold != f), arms, tie_tokens)
            chosen[eligible & (fold == f)] = arm
            record.append(arm)
        else:
            per = {}
            for fam in sorted(set(by[eligible].tolist())):
                arm = _best(R, T, eligible & (fold != f) & (by == fam), arms, tie_tokens)
                chosen[eligible & (fold == f) & (by == fam)] = arm
                per[fam] = arm
            record.append(per)
    return chosen, record


def version_rule(R: np.ndarray, T: np.ndarray, flag: np.ndarray, fold: np.ndarray,
                 eligible: np.ndarray) -> tuple[np.ndarray, list]:
    """Arm 0 when the flag is off; when it is on, the better of arms 1 and 2 on the flagged training
    requests (ties, or no flagged training request, to arm 1)."""
    chosen = np.full(len(fold), -1, dtype=np.int8)
    record = []
    for f in range(K_FOLDS):
        arm = _best(R, T, eligible & (fold != f) & flag, (1, 2), False)
        test = eligible & (fold == f)
        chosen[test & ~flag] = 0
        chosen[test & flag] = arm
        record.append(arm)
    return chosen, record


# bootstrap
class Resampler:
    """Whole groups drawn with replacement within each family, the same draws for every number, so that
    differences are paired. The trained policies and the cross-fitted choices are held fixed: the intervals
    describe the resampling of requests for these fitted policies, not the whole learning procedure.

    A family's value on a resample is the sum over the drawn groups divided by the number of drawn requests.
    A stream value is the families' values weighted by fixed weights."""

    def __init__(self, family: np.ndarray, group: np.ndarray, eligible: np.ndarray, reps: int = REPS,
                 seed: int = BOOT_SEED):
        rng = np.random.default_rng(seed)
        self.parts = {}
        for fam in FAMILIES:                                      # a fixed order, so the draws are reproducible
            idx = np.flatnonzero(eligible & (family == fam))
            if not len(idx):
                continue
            names = sorted(set(group[idx].tolist()))
            position = {g: j for j, g in enumerate(names)}
            gi = np.array([position[g] for g in group[idx]])
            G = len(names)
            draws = rng.integers(0, G, size=(reps, G))
            W = np.zeros((reps, G))
            np.add.at(W, (np.arange(reps)[:, None], draws), 1.0)
            sizes = np.bincount(gi, minlength=G).astype(float)
            self.parts[fam] = {"idx": idx, "gi": gi, "G": G, "W": W, "den": W @ sizes, "n": len(idx)}
        total = sum(p["n"] for p in self.parts.values())
        self.stream_weights = {fam: p["n"] / total for fam, p in self.parts.items()}
        self.equal_weights = {fam: 1 / len(self.parts) for fam in self.parts}

    def family(self, v: np.ndarray, fam: str) -> tuple[float, np.ndarray]:
        p = self.parts[fam]
        values = v[p["idx"]]
        if np.isnan(values).any():
            raise ValueError(f"{fam}: a value is missing")
        sums = np.bincount(p["gi"], weights=values, minlength=p["G"])
        return float(values.mean()), (p["W"] @ sums) / p["den"]

    def stream(self, v: np.ndarray, weights: dict | None = None) -> tuple[float, np.ndarray]:
        weights = self.stream_weights if weights is None else weights
        point, boot = 0.0, 0.0
        for fam in self.parts:
            p, b = self.family(v, fam)
            point, boot = point + weights[fam] * p, boot + weights[fam] * b
        return float(point), boot

    def scope(self, v: np.ndarray, scope: str) -> tuple[float, np.ndarray]:
        if scope == "stream":
            return self.stream(v)
        if scope == "equal_thirds":
            return self.stream(v, self.equal_weights)
        return self.family(v, scope)


def interval(boot: np.ndarray, level: float = 0.95) -> list[float]:
    """The two-sided percentile interval at `level`."""
    tail = 100 * (1 - level) / 2
    return [float(np.percentile(boot, tail)), float(np.percentile(boot, 100 - tail))]


def estimate(rs: Resampler, v: np.ndarray, scope: str, scale: float = 1.0, level: float = 0.95) -> dict:
    point, boot = rs.scope(v, scope)
    return {"value": scale * point, "ci": [scale * x for x in interval(boot, level)]}


# claims
def share_statement(lo: float, hi: float) -> str:
    """Section 8: the no-retrieval share of a family with its two-sided 95 % interval."""
    if lo > ABSTAIN_MIN:
        return "abstains"
    if hi < RETRIEVE_MAX:
        return "retrieves"
    return "mixed"


def headline(control_abstain_lo: float, share_diff_lo: float, pinned_minus_a0_lo_pp: float,
             stream_ni_lo90_pp: float) -> dict:
    """The four conditions of 16 November. All four are needed for "learns when to retrieve and when to
    abstain"; each is reported with its number whatever it gives."""
    parts = {
        "control_abstention_lower_limit_above_80pct": bool(control_abstain_lo > ABSTAIN_MIN),
        "retrieval_share_pinned_minus_control_lower_limit_above_zero": bool(share_diff_lo > 0),
        "pinned_policy_minus_a0_interval_above_zero": bool(pinned_minus_a0_lo_pp > 0),
        "stream_non_inferior": bool(stream_ni_lo90_pp > -NI_MARGIN_PP),
    }
    return {**parts, "all_four": all(parts.values())}


# analysis
def completeness(R: np.ndarray, family: np.ndarray, population: np.ndarray, ids: list) -> dict:
    """Section 2: a task missing any of its seven verdicts is left out and listed; a family with fewer than
    98 % complete tasks is stopped."""
    complete = ~np.isnan(R).any(axis=1)
    out = {}
    for fam in FAMILIES:
        pop = population & (family == fam)
        if not pop.any():
            continue
        share = float(complete[pop].mean())
        out[fam] = {"tasks": int(pop.sum()), "complete": int((pop & complete).sum()),
                    "incomplete": [ids[i] for i in np.flatnonzero(pop & ~complete)],
                    "stopped": bool(share < MIN_COMPLETE)}
    return out


def analyse(data: dict, chosen: dict, fallback: np.ndarray, eligible: np.ndarray, reps: int = REPS,
            seed: int = BOOT_SEED) -> dict:
    """Sections 7 and 8 for one population. `data` holds R and T (requests by arms), family, group, fold,
    flag and ids; `chosen` the learners' held-out choices (seeds by requests)."""
    R, T, family, group, fold, flag = (data[k] for k in ("R", "T", "family", "group", "fold", "flag"))
    rs = Resampler(family, group, eligible, reps, seed)
    scopes = [f for f in FAMILIES if f in rs.parts] + ["stream", "equal_thirds"]

    rows, choices = {}, {}
    for name in chosen:
        rows[name] = policy_values(R, T, chosen[name], eligible)
    for a in range(N_ARMS):
        rows[f"fixed_{a}"] = policy_values(R, T, np.where(eligible, a, -1), eligible)
    c, rec = cross_fitted(R, T, fold, eligible, tuple(range(N_ARMS)))
    rows["best_fixed"], choices["best_fixed"] = policy_values(R, T, c, eligible), rec
    c, rec = cross_fitted(R, T, fold, eligible, RETRIEVAL_ARMS, tie_tokens=True)
    rows["best_retrieval"], choices["best_retrieval"] = policy_values(R, T, c, eligible), rec
    c, rec = cross_fitted(R, T, fold, eligible, tuple(range(N_ARMS)), by=family)
    rows["best_fixed_per_family"], choices["best_fixed_per_family"] = policy_values(R, T, c, eligible), rec
    c, rec = version_rule(R, T, flag, fold, eligible)
    rows["version_rule"], choices["version_rule"] = policy_values(R, T, c, eligible), rec
    oracle = np.where(eligible, np.nanmax(np.where(np.isnan(R), -np.inf, R), axis=1), np.nan)

    out = {"requests": {f: rs.parts[f]["n"] for f in rs.parts}, "groups": {f: rs.parts[f]["G"] for f in rs.parts},
           "stream_weights": rs.stream_weights, "cross_fitted_choices_by_fold": choices, "policies": {}}
    for name, v in rows.items():
        entry = {}
        for scope in scopes:
            entry[scope] = {"pass_rate": estimate(rs, v["pass"], scope),
                            "no_retrieval_share": estimate(rs, v["abstain"], scope),
                            "mean_prompt_tokens": estimate(rs, v["tokens"], scope),
                            "arm_shares": [float(rs.scope(v["arm_share"][:, a], scope)[0]) for a in range(N_ARMS)]}
        out["policies"][name] = entry
    out["oracle_pass_rate"] = {scope: float(rs.scope(oracle, scope)[0]) for scope in scopes}
    out["fallback_share"] = {f: float(fallback[:, rs.parts[f]["idx"]].mean()) for f in rs.parts}

    out["learners"] = {}
    for name in chosen:
        p = rows[name]
        block = {"minus": {}, "token_ratio_to_best_retrieval": {}, "statements": {}}
        for other, o in rows.items():
            if other == name:
                continue
            block["minus"][other] = {scope: estimate(rs, p["pass"] - o["pass"], scope, 100.0) for scope in scopes}
        d = p["pass"] - rows["best_fixed"]["pass"]
        block["minus_best_fixed_ci90_pp"] = {scope: estimate(rs, d, scope, 100.0, 0.90)["ci"] for scope in scopes}
        for scope in scopes:
            num, nb = rs.scope(p["tokens"], scope)
            den, db = rs.scope(rows["best_retrieval"]["tokens"], scope)
            block["token_ratio_to_best_retrieval"][scope] = {"value": num / den, "ci": interval(nb / db)}
        # section 8
        st = block["statements"]
        for fam in rs.parts:
            lo, hi = out["policies"][name][fam]["no_retrieval_share"]["ci"]
            st[f"share_on_{fam}"] = share_statement(lo, hi)
        ni_lo = block["minus_best_fixed_ci90_pp"]["stream"][0]
        st["stream_non_inferior_to_best_fixed"] = bool(ni_lo > -NI_MARGIN_PP)
        st["efficiency_target"] = bool(ni_lo > -NI_MARGIN_PP and
                                       block["token_ratio_to_best_retrieval"]["stream"]["ci"][1] <= TOKEN_RATIO_MAX)
        for scope in ("stream", "version_pinned"):
            if scope in scopes:
                m = block["minus"]["fixed_0"][scope]
                st[f"accuracy_target_{scope}"] = bool(m["value"] >= ACCURACY_MIN_PP and m["ci"][0] > 0)
        if "control" in rs.parts and "version_pinned" in rs.parts:
            _pc, bc = rs.family(p["abstain"], "control")
            _pv, bv = rs.family(p["abstain"], "version_pinned")
            pc, pv = float(p["abstain"][rs.parts["control"]["idx"]].mean()), \
                float(p["abstain"][rs.parts["version_pinned"]["idx"]].mean())
            share_diff = {"value": pc - pv, "ci": interval(bc - bv)}       # (1 - pv) - (1 - pc)
            block["retrieval_share_pinned_minus_control"] = share_diff
            st["headline"] = headline(out["policies"][name]["control"]["no_retrieval_share"]["ci"][0],
                                      share_diff["ci"][0], block["minus"]["fixed_0"]["version_pinned"]["ci"][0], ni_lo)
        out["learners"][name] = block
    return out


def withhold(result: dict, stopped: list) -> dict:
    """Section 2: when a family has fewer than 98 % complete tasks, its rows, the stream rows and the
    headline are not evaluable. The numbers stay in the record; every statement that touches a stopped
    family or the stream is replaced by "not evaluable", so that no claim is made from them."""
    if not stopped:
        return result
    result["note"] = ("a family has fewer than 98 % complete tasks: its rows, the stream rows and the headline "
                      "are not evaluable and no claim is made from them")
    for block in result["learners"].values():
        st = block["statements"]
        for name in list(st):
            touches = name == "headline" or "stream" in name or name == "efficiency_target" or \
                any(name.endswith(f) for f in stopped)
            if touches:
                st[name] = "not evaluable"
    return result
