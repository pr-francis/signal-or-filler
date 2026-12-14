"""Paired contrasts and held-out library selection on DS-1000.

Keep origin groups intact across folds, bootstrap samples and sign flips.
The folds stay fixed during resampling. Content averages over arm pairs
within each problem, while coverage counts each problem once."""
from __future__ import annotations

from collections import Counter

import numpy as np

FOLD_SEED, BOOT_SEED, K_FOLDS, REPS = 42, 20261026, 5, 10_000


# groups and folds
def origin_groups(problem_ids: list[str], origin_ids: list[str]) -> list[str]:
    """The Origin problem each problem's perturbation chain ends at, as 'Library/qN' (gate protocol 2.1).
    `origin_ids` are DS-1000's perturbation_origin_id values, which index problems within one library."""
    origin_of = {}
    for p, o in zip(problem_ids, origin_ids):
        library, n = p.split("/")[1], int(p.rsplit("q", 1)[1])
        origin_of[(library, n)] = (library, int(o))

    def root(k):
        seen = []
        while origin_of[k] != k:
            if k in seen:
                raise ValueError(f"origin cycle at {k}")
            seen.append(k)
            k = origin_of[k]
        return k

    return [f"{lib}/q{n}" for lib, n in (root((p.split("/")[1], int(p.rsplit("q", 1)[1]))) for p in problem_ids)]


def group_order(key: str):
    """'Library/qN' sorts as (Library, N), the order step 3 gives its groups; another order would deal
    the groups to other folds."""
    library, n = key.rsplit("/q", 1)
    return library, int(n)


class Design:
    """Groups and folds for problems in a fixed order (the order of `adaptcode.matrix.load_matrix`:
    library, then DS-1000 id)."""

    def __init__(self, lib: np.ndarray, group_keys: list[str]):
        self.lib = np.asarray(lib, dtype=object)
        keys = sorted(set(group_keys), key=group_order)    # step 3 sorts (library, number) tuples
        index = {k: g for g, k in enumerate(keys)}
        self.keys = keys
        self.group = np.array([index[k] for k in group_keys])
        self.G = len(keys)
        self.libs = sorted(set(self.lib.tolist()))
        self.glib = np.array([self.lib[np.flatnonzero(self.group == g)[0]] for g in range(self.G)], dtype=object)
        self.gn = np.bincount(self.group, minlength=self.G)
        rng = np.random.default_rng(FOLD_SEED)
        gfold, offset = np.empty(self.G, dtype=int), 0
        for L in self.libs:
            gs = np.flatnonzero(self.glib == L)
            for j, g in enumerate(gs[rng.permutation(len(gs))]):
                gfold[g] = (offset + j) % K_FOLDS
            offset += len(gs)
        self.gfold = gfold
        self.fold = gfold[self.group]


# gate
def _group_sums(R: np.ndarray, d: Design) -> np.ndarray:
    GS = np.zeros((d.G, R.shape[1]))
    np.add.at(GS, d.group, R)
    return GS


def cross_fit(GS: np.ndarray, d: Design, c: np.ndarray) -> tuple[float, float]:
    """L0* and H_ctx* with group weights c (gate protocol 5.3, the reference computation)."""
    s_tot = c_tot = 0.0
    for f in range(K_FOLDS):
        tr, te = d.gfold != f, d.gfold == f
        a0 = int(np.argmax(c[tr] @ GS[tr]))
        s_tot += c[te] @ GS[te, a0]
        for L in d.libs:
            mtr, mte = tr & (d.glib == L), te & (d.glib == L)
            aL = int(np.argmax(c[mtr] @ GS[mtr])) if c[mtr] @ d.gn[mtr] > 0 else a0
            c_tot += c[mte] @ GS[mte, aL]
    n = c @ d.gn
    return s_tot / n, (c_tot - s_tot) / n


def verdict(H: float, Lb: float, T: float) -> str:
    if H >= T and Lb >= 0.5 * T:
        return "GO"
    return "CONDITIONAL GO" if Lb > 0 else "PIVOT"


def gate(R: np.ndarray, d: Design, arms: list[str], reps: int = REPS) -> dict:
    """Decision Gate 1 on a complete 0/1 matrix (problems x arms, arm 0 = no retrieval)."""
    R = np.asarray(R, dtype=float)
    if np.isnan(R).any():
        raise ValueError("the gate needs a complete matrix")
    GS = _group_sums(R, d)
    ones = np.ones(d.G)
    L0s, Hs = cross_fit(GS, d, ones)
    rb = np.random.default_rng(BOOT_SEED)
    Hb = np.empty(reps)
    for b in range(reps):
        cw = np.bincount(rb.choice(np.arange(d.G), d.G), minlength=d.G).astype(float)
        Hb[b] = cross_fit(GS, d, cw)[1]
    T = 0.10 * 100 * L0s + 1.0
    Lb = 100 * float(np.percentile(Hb, 2.5))
    per_arm = {a: float(R[:, i].mean()) for i, a in enumerate(arms)}
    return {"arms": arms, "n": int(R.shape[0]), "groups": int(d.G), "per_arm_pass": per_arm,
            "L0_in": float(R.mean(0).max()), "L2_oracle_in": float(R.max(1).mean()),
            "L0_star": float(L0s), "H_ctx_star_pp": 100 * float(Hs),
            "ci_pp": [100 * float(np.percentile(Hb, 2.5)), 100 * float(np.percentile(Hb, 97.5))],
            "T_pp": float(T), "L_pp": Lb, "verdict": verdict(100 * float(Hs), Lb, T),
            "boot_seed": BOOT_SEED, "fold_seed": FOLD_SEED, "reps": reps}


# paired contrasts
def paired_values(a: np.ndarray, b: np.ndarray, groups: np.ndarray, reps: int = REPS) -> dict:
    """Mean of a - b over problems, with the group bootstrap interval and the whole-group sign-flip test
    of `adaptcode.evaluation.stats.paired` (same seed, same resampling), for values that may be fractions.
    Problems where either value is NaN are left out and counted."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b, g = a[ok], b[ok], np.asarray(groups)[ok]
    if not len(a):
        return {"n": 0, "groups": 0, "missing": int((~ok).sum())}
    labels, gi = np.unique(g, return_inverse=True)
    diff = a - b
    gd, gn = np.bincount(gi, diff), np.bincount(gi).astype(float)
    rng = np.random.default_rng(BOOT_SEED)
    boot = np.empty(reps)
    for k in range(reps):
        w = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        boot[k] = (w @ gd) / (w @ gn)
    flips = np.random.default_rng(BOOT_SEED).choice([-1.0, 1.0], size=(reps, len(labels)))
    obs = abs(gd.sum())
    p = float((np.sum(np.abs(flips @ gd) >= obs - 1e-12) + 1) / (reps + 1))
    return {"n": int(len(a)), "groups": int(len(labels)), "missing": int((~ok).sum()),
            "a_mean": float(a.mean()), "b_mean": float(b.mean()), "diff_pp": float(100 * diff.mean()),
            "ci_pp": [float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
            "p_signflip": p}


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def content(real: np.ndarray, placebo: np.ndarray, groups: np.ndarray, mask: np.ndarray | None = None,
            reps: int = REPS) -> dict:
    """N2: per problem, the mean over arm pairs of (real pass - placebo pass); real and placebo are
    problems x pairs. `mask` (same shape) keeps only some pairs per problem (the exactly matched
    sensitivity analysis); a problem with no kept pair is left out."""
    real, placebo = np.asarray(real, dtype=float), np.asarray(placebo, dtype=float)
    if mask is not None:
        real, placebo = np.where(mask, real, np.nan), np.where(mask, placebo, np.nan)
    with np.errstate(invalid="ignore"):
        keep = ~np.isnan(real) & ~np.isnan(placebo)
        a = np.where(keep.any(1), np.nansum(np.where(keep, real, 0), 1) / np.maximum(keep.sum(1), 1), np.nan)
        b = np.where(keep.any(1), np.nansum(np.where(keep, placebo, 0), 1) / np.maximum(keep.sum(1), 1), np.nan)
    out = paired_values(a, b, groups, reps)
    out["pairs"] = int(real.shape[1])
    return out


def room(a0: np.ndarray, real: np.ndarray, placebo: np.ndarray, groups: np.ndarray, reps: int = REPS) -> dict:
    """N3: share passed by A0 or any real arm, minus share passed by A0 or any placebo arm."""
    a0 = np.asarray(a0, dtype=float)
    with_real = np.maximum(a0, np.asarray(real, dtype=float).max(1))
    with_placebo = np.maximum(a0, np.asarray(placebo, dtype=float).max(1))
    out = paired_values(with_real, with_placebo, groups, reps)
    out.update({"room_real_pp": float(100 * (with_real.mean() - a0.mean())),
                "room_placebo_pp": float(100 * (with_placebo.mean() - a0.mean()))})
    return out


def agreement(pairs: list[tuple[str, str]]) -> dict:
    """Repeated-prompt agreement: pairs of answer texts for the same prompt."""
    same = sum(x == y for x, y in pairs)
    return {"pairs": len(pairs), "identical": same, "share": (same / len(pairs)) if pairs else None}


def describe_counts(values) -> dict:
    return dict(sorted(Counter(values).items()))
