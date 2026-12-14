"""Paired group bootstrap, sign flips and Holm adjustment."""
from __future__ import annotations

from typing import Any

import numpy as np

SEED, REPS = 20261026, 10_000


def paired(a: np.ndarray, b: np.ndarray, groups: np.ndarray) -> dict[str, Any]:
    """a, b: float arrays with NaN where a result is missing; groups: origin-group labels."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b, g = a[ok], b[ok], groups[ok]
    if not len(a):
        return {"n": 0, "groups": 0, "missing": int((~ok).sum())}
    labels, gi = np.unique(g, return_inverse=True)
    d = a - b
    gd, gn = np.bincount(gi, d), np.bincount(gi).astype(float)
    rng = np.random.default_rng(SEED)
    boot = np.empty(REPS)
    for k in range(REPS):
        w = np.bincount(rng.integers(0, len(labels), len(labels)), minlength=len(labels))
        boot[k] = (w @ gd) / (w @ gn)
    flips = np.random.default_rng(SEED).choice([-1.0, 1.0], size=(REPS, len(labels)))
    obs = abs(gd.sum())
    p = float((np.sum(np.abs(flips @ gd) >= obs - 1e-12) + 1) / (REPS + 1))
    return {"n": int(len(a)), "groups": int(len(labels)), "missing": int((~ok).sum()),
            "a_rate": float(a.mean()), "b_rate": float(b.mean()), "diff_pp": float(100 * d.mean()),
            "ci_pp": (float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))),
            "fixes": int(((a == 1) & (b == 0)).sum()), "breaks": int(((a == 0) & (b == 1)).sum()), "p_signflip": p}


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out
