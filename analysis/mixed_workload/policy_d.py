"""Compare feedback from running code with feedback from passing tests."""
from __future__ import annotations

from concurrent.futures import ProcessPoolExecutor

import numpy as np

from analysis.mixed_workload import policy_c as pc

FAMILIES = ("ds1000", "control")
# feedback conditions (section 4): the reference, the condition under test, a reference with no information,
# and the sensitivity rule of the technical specification
CONDITIONS = ("verdict", "ran", "constant", "ran_live")
REFERENCE, UNDER_TEST = "verdict", "ran"
NO_FEEDBACK_ERRORS = ("ImportError", "ModuleNotFoundError")
NI_MARGIN_PP = pc.NI_MARGIN_PP                       # 0.5 points, part C's margin
CPU_CEILING_S = 4 * 3600                             # section 16


# the proxy
def ran_ds1000(exec_success, error_type, live: bool = False) -> float:
    """DS-1000 (section 2): the stored `exec_success` of the execution, which the sandbox runner set from
    the answer run inside the hidden-test harness. With `live` (the technical specification's rule) an import
    error gives no feedback (NaN)."""
    if live and error_type in NO_FEEDBACK_ERRORS:
        return float("nan")
    if int(exec_success) not in (0, 1):
        raise ValueError(f"exec_success is {exec_success!r}")
    return float(int(exec_success))


def ran_control(cls: str, error: str | None, live: bool = False) -> float:
    """The control (section 2), from part B's stored `class` and `error`: ran when the class is pass, or
    fail with `AssertionError` as the last error class; not ran for any other failure, a timeout or an
    out-of-memory kill; an infrastructure failure is left out (NaN). With `live` an import error gives no
    feedback (NaN)."""
    if cls == "infrastructure":
        return float("nan")
    if cls == "pass":
        return 1.0
    if live and error in NO_FEEDBACK_ERRORS:
        return float("nan")
    if cls == "fail":
        return float(error == "AssertionError")
    if cls in ("timeout", "out_of_memory"):
        return 0.0
    raise ValueError(f"unknown class {cls!r}")


def check_proxy(R: np.ndarray, P: np.ndarray, eligible: np.ndarray) -> None:
    """A pass always counts as ran: the proxy may call a wrong answer good and never a right answer bad. A
    stored record that breaks this is a fault in the loader or in the record, and stops the run."""
    bad = eligible[:, None] & (R == 1) & ~(P == 1)
    if bad.any():
        raise ValueError(f"{int(bad.sum())} answers pass the hidden tests and do not count as ran")


def feedback(R: np.ndarray, P: np.ndarray, P_live: np.ndarray) -> dict[str, np.ndarray]:
    """The matrix each condition's learner is told from."""
    return {"verdict": R, "ran": P, "constant": np.where(np.isnan(R), np.nan, 1.0), "ran_live": P_live}


# the replay with no feedback
def run_fold_gaps(F: np.ndarray, key: np.ndarray, X: np.ndarray, train: np.ndarray, test: np.ndarray, seed: int,
                  fold: int, epochs: int = pc.EPOCHS, n_keys: int | None = None,
                  learners: tuple = pc.LEARNERS) -> dict:
    """`policy_c.run_fold` with one change: when the feedback of the chosen arm is missing (NaN) the learner
    is not updated. The random streams, the order of the calls and the fallback for an unseen key are part
    C's, so with no missing value the choices equal `policy_c.run_fold`'s exactly. A key counts as seen when
    its learner was updated at least once."""
    from bandits.linucb import LinUCB
    n_keys = int(key.max()) + 1 if n_keys is None else n_keys
    streams = np.random.SeedSequence([int(seed), int(fold)]).spawn(4)
    order_rng = np.random.default_rng(streams[0])
    keyed = pc.KeyedTS(n_keys, np.random.default_rng(streams[1]))
    pooled = pc.KeyedTS(1, np.random.default_rng(streams[2]))
    lin = LinUCB(n_arms=pc.N_ARMS, seed=int(streams[3].generate_state(1)[0]), d=X.shape[1],
                 alpha=pc.LINUCB_ALPHA) if "linucb" in learners else None
    for _epoch in range(epochs):
        for i in order_rng.permutation(train):
            k = int(key[i])
            a = keyed.select(k)
            if not np.isnan(F[i, a]):
                keyed.update(k, a, F[i, a])
            a = pooled.select(0)
            if not np.isnan(F[i, a]):
                pooled.update(0, a, F[i, a])
            if lin is not None:
                a = lin.select(X[i])
                if not np.isnan(F[i, a]):
                    lin.update(X[i], a, F[i, a])
    pooled_arm = pooled.greedy(0)
    out = {"keyed_ts": np.empty(len(test), dtype=np.int8), "pooled_ts": np.full(len(test), pooled_arm, dtype=np.int8),
           "fallback": np.zeros(len(test), dtype=bool), "updates": keyed.S + keyed.F}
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
    F, key, X, fold, eligible, seed, epochs, n_keys, learners = args
    n = len(fold)
    chosen = {name: np.full(n, -1, dtype=np.int8) for name in learners}
    fallback = np.zeros(n, dtype=bool)
    for f in range(pc.K_FOLDS):
        train = np.flatnonzero(eligible & (fold != f))
        test = np.flatnonzero(eligible & (fold == f))
        if not len(test):
            continue
        got = run_fold_gaps(F, key, X, train, test, seed, f, epochs, n_keys, learners)
        for name in learners:
            chosen[name][test] = got[name]
        fallback[test] = got["fallback"]
    return {"chosen": chosen, "fallback": fallback}


def replay_gaps(F: np.ndarray, key: np.ndarray, X: np.ndarray, fold: np.ndarray, eligible: np.ndarray,
                seeds: tuple = pc.SEEDS, epochs: int = pc.EPOCHS, n_keys: int | None = None,
                learners: tuple = pc.LEARNERS, workers: int = 1) -> dict:
    """`policy_c.replay` for a feedback matrix that may hold missing values. The output has the same form."""
    values = F[eligible]
    if not np.isin(values[~np.isnan(values)], (0.0, 1.0)).all():
        raise ValueError("a feedback value is neither 0, 1 nor missing")
    n_keys = int(key.max()) + 1 if n_keys is None else n_keys
    jobs = [(F, key, X, fold, eligible, s, epochs, n_keys, learners) for s in seeds]
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            parts = list(pool.map(_one_seed, jobs))
    else:
        parts = [_one_seed(j) for j in jobs]
    return {"chosen": {name: np.stack([p["chosen"][name] for p in parts]) for name in learners},
            "fallback": np.stack([p["fallback"] for p in parts]), "seeds": list(seeds), "epochs": epochs}


def replay(condition: str, F: np.ndarray, key: np.ndarray, X: np.ndarray, fold: np.ndarray, eligible: np.ndarray,
           **kwargs) -> dict:
    """The replay of section 5 for one condition. Conditions with a value for every answer go through part
    C's frozen `policy_c.replay`, unchanged; only `ran_live` uses `replay_gaps`."""
    if condition not in CONDITIONS:
        raise ValueError(f"unknown condition {condition}")
    if condition == "ran_live":
        return replay_gaps(F, key, X, fold, eligible, **kwargs)
    return pc.replay(F, key, X, fold, eligible, **kwargs)


# numbers
def scope_values(rs: pc.Resampler, v: np.ndarray, scope: str) -> tuple[float, np.ndarray]:
    if scope == "stream":
        return rs.stream(v)
    if scope == "equal_halves":
        return rs.stream(v, rs.equal_weights)
    return rs.family(v, scope)


def estimate(rs: pc.Resampler, v: np.ndarray, scope: str, scale: float = 1.0, level: float = 0.95) -> dict:
    point, boot = scope_values(rs, v, scope)
    return {"value": scale * point, "ci": [scale * x for x in pc.interval(boot, level)]}


def scopes_of(rs: pc.Resampler) -> list[str]:
    fams = [f for f in FAMILIES if f in rs.parts]
    return fams + (["stream", "equal_halves"] if len(fams) > 1 else [])


def proxy_as_label(R: np.ndarray, P: np.ndarray, rs: pc.Resampler) -> dict:
    """Section 7 A, a description: per family and arm the share of answers that ran, the pass rate, the share
    of the answers that ran which fail the hidden tests, and the share of answers where proxy and verdict
    agree; the arms ranked by each of the two."""
    out = {}
    for fam in (f for f in FAMILIES if f in rs.parts):
        arms = []
        for a in range(pc.N_ARMS):
            ran, passed = P[:, a], R[:, a]
            wrong = np.where(np.isnan(ran) | np.isnan(passed), np.nan, ran * (1 - passed))
            agree = np.where(np.isnan(ran) | np.isnan(passed), np.nan, (ran == passed).astype(float))
            num, nb = rs.family(wrong, fam)
            den, db = rs.family(ran, fam)
            with np.errstate(divide="ignore", invalid="ignore"):
                ratio = {"value": num / den if den else float("nan"), "ci": pc.interval(nb / db) if den else [float("nan")] * 2}
            arms.append({"arm": a, "ran_share": estimate(rs, ran, fam), "pass_rate": estimate(rs, passed, fam),
                         "ran_and_failed_share_of_ran": ratio, "agreement": estimate(rs, agree, fam)})
        out[fam] = {"arms": arms,
                    "arms_by_ran_share": sorted(range(pc.N_ARMS), key=lambda a: (-arms[a]["ran_share"]["value"], a)),
                    "arms_by_pass_rate": sorted(range(pc.N_ARMS), key=lambda a: (-arms[a]["pass_rate"]["value"], a))}
    return out


# statements
def control_statement(lo: float, hi: float) -> str:
    """Section 8 A, part C's rule on the no-retrieval share of the control with its two-sided 95 % interval.
    Not meeting "abstains" is reported as "abstention not established", which is not evidence that the policy
    does not abstain."""
    got = pc.share_statement(lo, hi)
    return "abstention not established" if got == "mixed" else got


def direction(ci: list[float], lower: str = "lower", higher: str = "higher") -> str:
    """A difference with its two-sided 95 % interval: lower, higher, or no demonstrated difference."""
    if ci[1] < 0:
        return lower
    if ci[0] > 0:
        return higher
    return "no demonstrated difference"


def pass_statement(ci95: list[float], ci90: list[float]) -> dict:
    """Section 8 C: the pass rate of the proxy-fed policy minus the verdict-fed policy, in points.
    "Statistically lower" and "non-inferior within 0.5 points" are separate rules and can both hold."""
    return {"direction": direction(ci95, "statistically lower", "statistically higher"),
            "non_inferior_within_margin": bool(ci90[0] > -NI_MARGIN_PP)}


# analysis
def completeness(R: np.ndarray, P: np.ndarray, family: np.ndarray, ids: list) -> tuple[np.ndarray, dict]:
    """Section 3: a task missing any of its seven verdicts or proxy values is left out and listed; a family
    with fewer than 98 % complete tasks is stopped."""
    complete = ~np.isnan(R).any(axis=1) & ~np.isnan(P).any(axis=1)
    out = {}
    for fam in FAMILIES:
        pop = family == fam
        if not pop.any():
            continue
        out[fam] = {"tasks": int(pop.sum()), "complete": int((pop & complete).sum()),
                    "incomplete": [ids[i] for i in np.flatnonzero(pop & ~complete)],
                    "stopped": bool(float(complete[pop].mean()) < pc.MIN_COMPLETE)}
    return complete, out


def analyse(data: dict, chosen: dict, fallback: dict, eligible: np.ndarray, reps: int = pc.REPS,
            seed: int = pc.BOOT_SEED) -> dict:
    """Sections 6 to 8. `data` holds R (verdicts), P (the proxy), T (prompt tokens), family, group, fold and
    ids; `chosen[condition][learner]` the held-out choices (seeds by requests); `fallback[condition]` the
    requests that got the pooled learner's arm. Every policy is valued on R: feedback never enters the
    evaluation."""
    R, P, T, family, group, fold = (data[k] for k in ("R", "P", "T", "family", "group", "fold"))
    rs = pc.Resampler(family, group, eligible, reps, seed)
    scopes = scopes_of(rs)
    conditions = [c for c in CONDITIONS if c in chosen]
    learners = list(chosen[conditions[0]])

    def block(v: dict) -> dict:
        return {scope: {"pass_rate": estimate(rs, v["pass"], scope),
                        "no_retrieval_share": estimate(rs, v["abstain"], scope),
                        "mean_prompt_tokens": estimate(rs, v["tokens"], scope),
                        "arm_shares": [float(scope_values(rs, v["arm_share"][:, a], scope)[0])
                                       for a in range(pc.N_ARMS)]} for scope in scopes}

    values = {c: {name: pc.policy_values(R, T, chosen[c][name], eligible) for name in learners} for c in conditions}
    comparators, record = {}, {}
    for a in range(pc.N_ARMS):
        comparators[f"fixed_{a}"] = pc.policy_values(R, T, np.where(eligible, a, -1), eligible)
    c, rec = pc.cross_fitted(R, T, fold, eligible, tuple(range(pc.N_ARMS)))
    comparators["best_fixed_by_verdict"], record["best_fixed_by_verdict"] = pc.policy_values(R, T, c, eligible), rec
    c, rec = pc.cross_fitted(P, T, fold, eligible, tuple(range(pc.N_ARMS)))          # most answers that ran
    comparators["best_fixed_by_proxy"], record["best_fixed_by_proxy"] = pc.policy_values(R, T, c, eligible), rec
    oracle = np.where(eligible, np.nanmax(np.where(np.isnan(R), -np.inf, R), axis=1), np.nan)

    out = {"requests": {f: rs.parts[f]["n"] for f in rs.parts}, "groups": {f: rs.parts[f]["G"] for f in rs.parts},
           "stream_weights": rs.stream_weights, "cross_fitted_choices_by_fold": record,
           "proxy_as_label": proxy_as_label(R, P, rs),
           "policies": {c: {name: block(values[c][name]) for name in learners} for c in conditions},
           "comparators": {name: block(v) for name, v in comparators.items()},
           "oracle_pass_rate": {scope: float(scope_values(rs, oracle, scope)[0]) for scope in scopes},
           "fallback_share": {c: {f: float(fallback[c][:, rs.parts[f]["idx"]].mean()) for f in rs.parts}
                              for c in conditions},
           "contrasts": {}, "statements": {}}

    def diff(a: dict, b: dict, what: str, scope: str, level: float = 0.95) -> dict:
        return estimate(rs, a[what] - b[what], scope, 100.0, level)

    pairs = [(a, b) for a, b in (("ran", "verdict"), ("ran_live", "verdict"), ("constant", "verdict"),
                                 ("ran", "constant")) if a in conditions and b in conditions]
    for name in learners:
        entry = {}
        for a, b in pairs:
            entry[f"{a}_minus_{b}"] = {scope: {
                "pass_rate_pp": diff(values[a][name], values[b][name], "pass", scope),
                "pass_rate_pp_ci90": diff(values[a][name], values[b][name], "pass", scope, 0.90)["ci"],
                "no_retrieval_share_pp": diff(values[a][name], values[b][name], "abstain", scope)} for scope in scopes}
        for c in conditions:
            for other in ("best_fixed_by_verdict", "best_fixed_by_proxy", "fixed_0"):
                entry[f"{c}_minus_{other}"] = {scope: {"pass_rate_pp": diff(values[c][name], comparators[other], "pass", scope)}
                                               for scope in scopes}
        out["contrasts"][name] = entry

        st = {}
        if "control" in rs.parts:
            for c in conditions:
                lo, hi = out["policies"][c][name]["control"]["no_retrieval_share"]["ci"]
                st[f"{c}_policy_on_control"] = control_statement(lo, hi)
        for a, b in pairs:
            m = entry[f"{a}_minus_{b}"]
            if "control" in rs.parts:
                st[f"no_retrieval_share_on_control_{a}_minus_{b}"] = direction(m["control"]["no_retrieval_share_pp"]["ci"])
            for scope in scopes:
                st[f"pass_rate_{scope}_{a}_minus_{b}"] = pass_statement(m[scope]["pass_rate_pp"]["ci"],
                                                                         m[scope]["pass_rate_pp_ci90"])
        out["statements"][name] = st
    return out


def withhold(result: dict, stopped: list) -> dict:
    """Section 3: when a family has fewer than 98 % complete tasks, no statement is made. The numbers stay
    in the record and every statement is replaced by "not evaluable"."""
    if not stopped:
        return result
    result["note"] = "a family has fewer than 98 % complete tasks: the statements are not evaluable"
    for st in result["statements"].values():
        for name in list(st):
            st[name] = "not evaluable"
    return result


def within_ceiling(cpu_seconds_used: float) -> bool:
    """Section 16: no replay starts once the CPU time used has reached the ceiling of four CPU hours."""
    return cpu_seconds_used < CPU_CEILING_S
