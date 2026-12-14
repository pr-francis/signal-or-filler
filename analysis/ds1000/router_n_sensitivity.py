"""Compare four 384-dimensional routers on the same grouped folds.

The passage router chose the smallest penalty parameter in every fold.
We extend its grid, vary scaling and fit a ridge model to paired differences.
The synthetic benchmark has a known oracle gain of about four points.
Use evaluate_on_arrays for the public whole-document matrix.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    import sqlite3

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402
from analysis.whole_document.freeze_inputs import keyed_csv, rewards  # noqa: E402

from analysis.ds1000 import n_stats as st  # noqa: E402
from adaptcode.routing import learners as Lr  # noqa: E402
from adaptcode.routing.logistic import Logistic  # noqa: E402

ORIG_C_GRID = tuple(Lr.C_GRID)                                # (0.1, 1.0, 10.0), the frozen grid
EXTENDED_C_GRID = (1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
RIDGE_LAM_GRID = (1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0)
VARIANT_NAMES = ("orig_std_c01_10", "std_extended_c", "raw_l2_extended_c", "contrast_ridge_raw")
BOOT_SEED, REPS = 20261026, 10_000
SYNTH_SEED = 20261210
STORED_A0_PASS = 0.441
K_FOLDS = 5

G_FOLDS = paths.WHOLE_DOCUMENT / "folds.csv"
FREEZE_EMB_JSON = paths.DS1000 / "freeze" / "question_embeddings.json"
DEFAULT_OUT = paths.DS1000 / "audit_2026_12_10"

ARM_LABELS = {0: "none (A0)", 1: "docs k=1", 2: "docs k=5", 3: "stackoverflow k=1", 4: "stackoverflow k=5",
              5: "github k=1", 6: "github k=5", 11: "placebo k=1", 19: "placebo set 2", 20: "placebo set 3",
              16: "correct_docs", 17: "placebo_docs_other_library", 18: "placebo_docs_same_library"}
N3_OVERALL_ARMS = (1, 2, 3, 4, 5, 6, 11, 19, 20)
N3_BOUND_ARMS = (16, 17, 18)


# folds
def load_frozen_folds(pids: list[str], path: Path | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(outer, inner, closure groups) for `pids` from G's frozen folds.csv; mirrors `router_n.g_folds`."""
    rows = keyed_csv(path or G_FOLDS)
    missing = [p for p in pids if p not in rows]
    if missing:
        raise ValueError(f"{len(missing)} problem ids are not in {path or G_FOLDS} (first: {missing[0]})")
    outer = np.array([int(rows[p]["outer_fold"]) for p in pids])
    inner = np.array([[int(rows[p][f"inner_in_outer{f}"]) for p in pids] for f in range(K_FOLDS)])
    groups = np.array([rows[p]["closure_group"] for p in pids], dtype=object)
    return outer, inner, groups


g_folds = load_frozen_folds


def validate_no_leakage(outer: np.ndarray, inner: np.ndarray, groups: np.ndarray) -> dict:
    """Raise unless every closure group sits inside one outer fold and, within each outer training set,
    inside one inner fold (test rows carry inner fold -1 for that outer fold)."""
    outer, inner, groups = np.asarray(outer), np.asarray(inner), np.asarray(groups, dtype=object)
    if inner.shape != (len(set(outer.tolist())), len(outer)):
        raise ValueError(f"inner folds have shape {inner.shape}, expected ({len(set(outer.tolist()))}, {len(outer)})")
    for g in np.unique(groups):
        rows = groups == g
        if len(set(outer[rows].tolist())) != 1:
            raise ValueError(f"closure group {g} spans outer folds {sorted(set(outer[rows].tolist()))}")
    for pos, f in enumerate(sorted(set(outer.tolist()))):
        row = inner[pos]
        train, test = outer != f, outer == f
        if row is None or (row[test] != -1).any():
            raise ValueError(f"outer fold {f}: test rows must have inner fold -1")
        if (row[train] < 0).any():
            raise ValueError(f"outer fold {f}: training rows must have an inner fold")
        for g in np.unique(groups[train]):
            rows = train & (groups == g)
            if len(set(row[rows].tolist())) != 1:
                raise ValueError(f"closure group {g} spans inner folds of outer fold {f}")
    return {"n_groups": int(len(np.unique(groups))), "outer_folds": [int(f) for f in sorted(set(outer.tolist()))],
            "groups_spanning_outer_folds": 0, "groups_spanning_inner_folds": 0}


# logistic variants
class _RawScaler:
    """Drops the constant column and applies no scaling (the logistic model keeps its own intercept)."""

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, float)[:, 1:]


def _std_scaler(X: np.ndarray):
    return Lr.Standardiser(X)


def _raw_scaler(_X: np.ndarray):
    return _RawScaler()


def fit_logistic_C(X: np.ndarray, obs, C: float, scaler_factory, n_arms: int):
    """One fit at a fixed C for every arm, mirroring `learners.fit_supervised_C` (constant-label and
    no-row fallbacks included) but with a caller-chosen scaler instead of always the Standardiser."""
    tasks = np.unique(obs.rows)
    sc = scaler_factory(X[tasks])
    pooled = float(obs.rewards.mean()) if obs.n else 0.5
    fit = Lr.SupervisedFit(C=C, scaler=sc)
    for a in range(n_arms):
        m = obs.arms == a
        y = obs.rewards[m]
        if m.sum() == 0:
            fit.models.append(("const", pooled))
            fit.fallbacks.append((a, "no rows"))
        elif y.min() == y.max():
            fit.models.append(("const", (y.sum() + 1) / (len(y) + 2)))
            fit.fallbacks.append((a, "constant labels"))
        else:
            lr = Logistic(C=C).fit(sc(X[obs.rows[m]]), y)
            if not lr.converged:
                raise RuntimeError(f"logistic fit for action {a} did not converge (grad {lr.grad_norm:.2e})")
            fit.models.append(lr)
    return fit


def _fit_logistic_fold(kind: str, X: np.ndarray, obs, inner_f: np.ndarray, n_arms: int):
    """Refit one outer training set for a logistic variant; returns (scorer, fold-info dict)."""
    if kind == "orig_std_c01_10":
        scorer, details, _fit = Lr.fit_supervised(X, obs, inner_f)      # exact frozen path
        return (lambda Xq: scorer(Xq)[:, :n_arms],
                {"C": details["C"], "inner_logloss": {str(k): v for k, v in details["inner_logloss"].items()},
                 "fallbacks": [list(x) for x in details["fallbacks"] if x[0] < n_arms]})
    if kind == "std_extended_c":
        factory = _std_scaler
    elif kind in ("raw_l2_extended_c", "raw_fixed_c01"):
        factory = _raw_scaler
    else:
        raise ValueError(f"unknown logistic variant {kind}")
    if kind == "raw_fixed_c01":
        fit = fit_logistic_C(X, obs, 0.1, factory, n_arms)
        return fit.proba, {"C": 0.1, "inner_logloss": {}, "fallbacks": [list(x) for x in fit.fallbacks]}
    C, losses = Lr.tune(X, obs, inner_f, EXTENDED_C_GRID,
                        lambda X_, o, g: fit_logistic_C(X_, o, g, factory, n_arms),
                        Lr.supervised_loss, prefer=min)
    fit = fit_logistic_C(X, obs, C, factory, n_arms)
    return fit.proba, {"C": C, "inner_logloss": {str(k): v for k, v in losses.items()},
                       "fallbacks": [list(x) for x in fit.fallbacks]}


def _per_arm_logloss(proba: np.ndarray, R: np.ndarray) -> list[float]:
    p = np.clip(np.asarray(proba, float), 1e-12, 1 - 1e-12)
    losses = -(R * np.log(p) + (1 - R) * np.log(1 - p))
    return [float(v) for v in losses.mean(0)]


def _best_fixed(R: np.ndarray, outer: np.ndarray) -> tuple[np.ndarray, dict[int, int]]:
    fixed = np.empty(len(R))
    best_of = {}
    for f in sorted(set(outer.tolist())):
        train, test = outer != f, outer == f
        best = int(np.argmax(R[train].sum(0)))
        best_of[int(f)] = best
        fixed[test] = R[test, best]
    return fixed, best_of


def _summarise(router: np.ndarray, fixed: np.ndarray, chosen: np.ndarray, proba: np.ndarray | None,
               R: np.ndarray, folds: list[dict], groups: np.ndarray, reps: int, hyper: str) -> dict:
    out = {
        "held_out_pass_rate": float(router.mean()),
        "best_fixed_pass_rate": float(fixed.mean()),
        "paired_vs_best_fixed": st.paired_values(router, fixed, groups, reps=reps),
        "folds": folds,
        "chosen_hyperparameters": [fold[hyper] for fold in folds],
        "arm_selection_counts": {str(a): int((chosen == a).sum()) for a in range(R.shape[1])},
        "mean_heldout_logloss": None,
        "mean_logloss_per_arm": None,
    }
    if proba is not None:
        per_arm = _per_arm_logloss(proba, R)
        out["mean_logloss_per_arm"] = per_arm
        out["mean_heldout_logloss"] = float(np.mean(per_arm))
    return out


def _run_logistic_variant(X_emb: np.ndarray, R: np.ndarray, outer: np.ndarray, inner: np.ndarray,
                          groups: np.ndarray, kind: str, reps: int) -> dict:
    n, A = R.shape
    X = np.column_stack([np.ones(n), X_emb])
    router, chosen = np.empty(n), np.empty(n, dtype=int)
    proba_all = np.empty((n, A))
    ref_router, ref_chosen, ref_proba = (np.empty(n), np.empty(n, dtype=int), np.empty((n, A))) \
        if kind == "raw_l2_extended_c" else (None, None, None)
    folds, ref_folds = [], []
    fixed, best_of = _best_fixed(R, outer)
    for pos, f in enumerate(sorted(set(outer.tolist()))):
        train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
        obs = Lr.full_information(R, train)
        scorer, info = _fit_logistic_fold(kind, X, obs, inner[pos], A)
        probs = scorer(X[test])
        pick = Lr.decide(probs)
        router[test], chosen[test], proba_all[test] = R[test, pick], pick, probs
        folds.append({"fold": int(f), "train_n": int(len(train)), "test_n": int(len(test)),
                      "best_fixed_arm": best_of[int(f)], **info})
        if ref_router is not None:
            rscorer, rinfo = _fit_logistic_fold("raw_fixed_c01", X, obs, inner[pos], A)
            rprobs = rscorer(X[test])
            rpick = Lr.decide(rprobs)
            ref_router[test], ref_chosen[test], ref_proba[test] = R[test, rpick], rpick, rprobs
            ref_folds.append({"fold": int(f), "train_n": int(len(train)), "test_n": int(len(test)),
                              "best_fixed_arm": best_of[int(f)], **rinfo})
    result = _summarise(router, fixed, chosen, proba_all, R, folds, groups, reps, "C")
    if ref_router is not None:
        result["fixed_C_0.1_raw_reference"] = _summarise(ref_router, fixed, ref_chosen, ref_proba, R,
                                                          ref_folds, groups, reps, "C")
    return result


# contrast ridge
def ridge_fit(X: np.ndarray, Y: np.ndarray, lam: float) -> tuple[np.ndarray, np.ndarray]:
    """Ridge with an unpenalised intercept (by centring): returns (W, intercept)."""
    X, Y = np.asarray(X, float), np.asarray(Y, float)
    xm, ym = X.mean(0), Y.mean(0)
    Xc, Yc = X - xm, Y - ym
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(X.shape[1]), Xc.T @ Yc)
    return W, ym - xm @ W


def contrast_decide(pred: np.ndarray) -> np.ndarray:
    """pred is (n, A-1) contrasts against arm 0: arm 0 if every prediction is <= 0, else the argmax arm."""
    pred = np.asarray(pred, float)
    return np.where(pred.max(1) <= 0, 0, 1 + np.argmax(pred, axis=1)).astype(int)


def _tune_contrast_ridge(X: np.ndarray, R: np.ndarray, train: np.ndarray, inner_f: np.ndarray):
    inner_vals = sorted(set(inner_f[train].tolist()))
    losses = {}
    for lam in RIDGE_LAM_GRID:
        tot = 0.0
        for j in inner_vals:
            tr = train[inner_f[train] != j]
            va = train[inner_f[train] == j]
            W, b = ridge_fit(X[tr], R[tr, 1:] - R[tr, 0:1], lam)
            tot += float(((X[va] @ W + b - (R[va, 1:] - R[va, 0:1])) ** 2).sum())
        losses[lam] = round(tot, 9)
    best = min(losses.values())
    lam = max(g for g in RIDGE_LAM_GRID if losses[g] == best)          # ties to the stronger penalty
    W, b = ridge_fit(X[train], R[train, 1:] - R[train, 0:1], lam)
    return W, b, lam, {str(k): v for k, v in losses.items()}


def _run_contrast_variant(X_emb: np.ndarray, R: np.ndarray, outer: np.ndarray, inner: np.ndarray,
                          groups: np.ndarray, reps: int) -> dict:
    n, A = R.shape
    router, chosen = np.empty(n), np.empty(n, dtype=int)
    folds = []
    fixed, best_of = _best_fixed(R, outer)
    for pos, f in enumerate(sorted(set(outer.tolist()))):
        train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
        W, b, lam, losses = _tune_contrast_ridge(X_emb, R, train, inner[pos])
        pick = contrast_decide(X_emb[test] @ W + b)
        router[test], chosen[test] = R[test, pick], pick
        folds.append({"fold": int(f), "train_n": int(len(train)), "test_n": int(len(test)),
                      "best_fixed_arm": best_of[int(f)], "lam": lam, "inner_contrast_sse": losses})
    return _summarise(router, fixed, chosen, None, R, folds, groups, reps, "lam")


def run_router_variants(X_emb: np.ndarray, R: np.ndarray, outer: np.ndarray, inner: np.ndarray,
                        groups: np.ndarray, *, reps: int = REPS,
                        variants: tuple[str, ...] = VARIANT_NAMES) -> dict:
    """All four variants on the same folds. `X_emb` is (n, dim) (the raw L2-normalised embeddings);
    `R` is (n, A) 0/1 outcomes. Returns one summary dict per variant."""
    X_emb, R = np.asarray(X_emb, float), np.asarray(R, float)
    if X_emb.ndim != 2 or R.ndim != 2 or X_emb.shape[0] != R.shape[0]:
        raise ValueError(f"X {X_emb.shape} and R {R.shape} must be (n, dim) and (n, A) with the same n")
    if np.isnan(R).any():
        raise ValueError("R must be complete (no missing outcomes)")
    validate_no_leakage(outer, inner, groups)
    out = {}
    for name in variants:
        if name == "contrast_ridge_raw":
            out[name] = _run_contrast_variant(X_emb, R, outer, inner, groups, reps)
        elif name in VARIANT_NAMES:
            out[name] = _run_logistic_variant(X_emb, R, outer, inner, groups, name, reps)
        else:
            raise ValueError(f"unknown variant {name}; known: {VARIANT_NAMES}")
    return out


# synthetic benchmark
def _grouped_folds(rng: np.random.Generator, n: int, group_size: int, n_folds: int = K_FOLDS):
    """Outer folds by dealing shuffled closure groups round-robin; inner folds likewise inside each
    outer training set (test rows get inner fold -1), exactly the frozen folds' convention."""
    n_groups = (n + group_size - 1) // group_size
    group_of = np.arange(n) // group_size
    shuffled = np.arange(n_groups)
    rng.shuffle(shuffled)
    gfold = np.empty(n_groups, dtype=int)
    for j, g in enumerate(shuffled):
        gfold[g] = j % n_folds
    outer = gfold[group_of]
    inner = np.full((n_folds, n), -1, dtype=int)
    for f in range(n_folds):
        train_groups = [g for g in range(n_groups) if gfold[g] != f]
        dealt = {int(g): j % n_folds for j, g in enumerate(rng.permutation(train_groups))}
        for i in range(n):
            if outer[i] != f:
                inner[f, i] = dealt[int(group_of[i])]
    groups = np.array([f"synthetic/g{g}" for g in group_of], dtype=object)
    return outer, inner, groups


def synthetic_data(n: int = 1000, dim: int = 384, n_arms: int = 7, seed: int = SYNTH_SEED,
                   tau: float = 0.20, alpha: float = 1.0, signal_k: int = 12, group_size: int = 4) -> dict:
    """L2-normalised `dim`-D embeddings with a decaying spectrum (column scales j^-alpha, hence sample
    singular values decaying the same way) and per-arm logits base_a + tau * (standardised linear score
    in the first `signal_k` coordinates). At the defaults the true oracle routing gain over the best
    fixed arm (of the true probabilities) is about +4 pp. Outcomes are Bernoulli draws from those
    probabilities, so no variant can read the generating probabilities."""
    rng = np.random.default_rng(seed)
    j = np.arange(1, dim + 1)
    sigma = j ** (-alpha)
    sigma = sigma / np.sqrt((sigma ** 2).sum())
    Z = rng.standard_normal((n, dim)) * sigma
    X = Z / np.linalg.norm(Z, axis=1, keepdims=True)
    W = rng.standard_normal((n_arms, signal_k))
    W = W / np.linalg.norm(W, axis=1, keepdims=True)
    scores = X[:, :signal_k] @ W.T
    scores = (scores - scores.mean(0)) / scores.std(0)
    base_full = np.array([-0.25, -0.05, -0.15, -0.35, -0.20, -0.10, -0.30])[:n_arms]
    if len(base_full) < n_arms:                       # only used if a caller asks for more arms
        base_full = np.concatenate([base_full, np.full(n_arms - len(base_full), -0.25)])
    probs = 1.0 / (1.0 + np.exp(-(base_full[None, :] + tau * scores)))
    R = (rng.random((n, n_arms)) < probs).astype(float)
    outer, inner, groups = _grouped_folds(rng, n, group_size)
    oracle_gain_pp = 100 * float(probs.max(1).mean() - probs.mean(0).max())
    return {"X": X, "R": R, "probs": probs, "outer": outer, "inner": inner, "groups": groups,
            "params": {"n": n, "dim": dim, "n_arms": n_arms, "seed": seed, "tau": tau, "alpha": alpha,
                       "signal_k": signal_k, "group_size": group_size,
                       "oracle_gain_pp": oracle_gain_pp, "true_best_fixed_arm": int(np.argmax(probs.mean(0))),
                       "true_per_arm_pass": [float(v) for v in probs.mean(0)],
                       "realized_per_arm_pass": [float(v) for v in R.mean(0)],
                       "n_groups": int(len(np.unique(groups)))}}


def synthetic_benchmark(*, reps: int = REPS, variants: tuple[str, ...] = VARIANT_NAMES, **kwargs) -> dict:
    data = synthetic_data(**kwargs)
    return {"params": data["params"], "leakage_validation": validate_no_leakage(data["outer"], data["inner"], data["groups"]),
            "variants": run_router_variants(data["X"], data["R"], data["outer"], data["inner"], data["groups"],
                                            reps=reps, variants=variants)}


# N3 flips
def flip_stats(a0: np.ndarray, arm: np.ndarray) -> dict:
    """Fix/break/flip counts of one arm against A0 over the problems where both are recorded (0/1)."""
    a0, arm = np.asarray(a0, float), np.asarray(arm, float)
    keep = (a0 >= 0) & (arm >= 0)
    a, x = a0[keep].astype(int), arm[keep].astype(int)
    n = int(len(a))
    fixes = int(((a == 0) & (x == 1)).sum())
    breaks = int(((a == 1) & (x == 0)).sum())
    n_a0_fail, n_a0_pass = int((a == 0).sum()), int((a == 1).sum())
    return {"n": n,
            "a0_pass_rate": float(a.mean()) if n else None,
            "arm_pass_rate": float(x.mean()) if n else None,
            "fixes_0_to_1": fixes, "breaks_1_to_0": breaks,
            "fix_rate_0_to_1": fixes / n if n else None,
            "break_rate_1_to_0": breaks / n if n else None,
            "fix_rate_among_a0_failures": fixes / n_a0_fail if n_a0_fail else None,
            "break_rate_among_a0_passes": breaks / n_a0_pass if n_a0_pass else None,
            "total_flips": fixes + breaks,
            "flip_rate": (fixes + breaks) / n if n else None,
            "break_to_fix_ratio": breaks / fixes if fixes else None}


def n3_from_columns(columns: dict[int, np.ndarray], bound_mask: np.ndarray | None = None) -> dict:
    """N3 diagnostic from aligned 0/1/-1 outcome columns keyed by arm id (A0 is arm 0)."""
    if 0 not in columns:
        raise ValueError("columns must contain arm 0 (A0)")
    a0 = np.asarray(columns[0], float)
    overall = {str(a): flip_stats(a0, columns[a]) for a in N3_OVERALL_ARMS if a in columns}
    missing = [a for a in N3_OVERALL_ARMS if a not in columns]
    bound = {"n_bound_problems": 0, "arms_vs_a0": {}}
    if bound_mask is not None:
        bound_mask = np.asarray(bound_mask, bool)
        bound["n_bound_problems"] = int(bound_mask.sum())
        bound["a0_pass_rate"] = float(a0[bound_mask & (a0 >= 0)].mean()) if (bound_mask & (a0 >= 0)).any() else None
        bound["arms_vs_a0"] = {str(a): flip_stats(a0[bound_mask], np.asarray(columns[a], float)[bound_mask])
                               for a in N3_BOUND_ARMS if a in columns}
        b17, b18 = bound["arms_vs_a0"].get("17"), bound["arms_vs_a0"].get("18")
        if b17 and b18 and b17["flip_rate"] is not None and b18["flip_rate"] is not None:
            bound["same_library_minus_other_library_flip_pp"] = 100 * (b18["flip_rate"] - b17["flip_rate"])
    return {"a0_pass_rate": float(a0[a0 >= 0].mean()) if (a0 >= 0).any() else None,
            "n_problems": int(len(a0)),
            "arms_vs_a0": overall,
            "arms_missing": missing,
            "bound": bound}


# database access
def _connect_ro(db_path: Path) -> sqlite3.Connection:
    import sqlite3

    if not Path(db_path).exists():
        raise FileNotFoundError(f"database not found: {db_path}")
    return sqlite3.connect(Path(db_path).resolve().as_uri() + "?mode=ro", uri=True)


def _frozen(con: sqlite3.Connection) -> tuple[str | None, str | None]:
    has = con.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='config'").fetchone()
    if not has:
        return None, None
    cfg = dict(con.execute("SELECT key, value FROM config WHERE key IN ('frozen_model_id', 'frozen_decode_hash')"))
    return cfg.get("frozen_model_id"), cfg.get("frozen_decode_hash")


def load_questions(db_path) -> tuple[list[str], list[str]]:
    """The 1,000 DS-1000 questions straight from the database's `problems` table; no external download."""
    con = _connect_ro(Path(db_path))
    try:
        rows = con.execute("SELECT problem_id, prompt, library FROM problems ORDER BY problem_id").fetchall()
    finally:
        con.close()
    return [r[0] for r in rows], [r[1] or "" for r in rows]


def load_db_columns(db_path, arms, *, model_id: str | None = None, decode_hash: str | None = None):
    """(problem_ids, {arm: 0/1/-1 column}) from `executions` at the database's frozen decode hash
    (sample_idx = 0), problem ids in `ORDER BY problem_id` order."""
    con = _connect_ro(Path(db_path))
    try:
        pids = [r[0] for r in con.execute("SELECT problem_id FROM problems ORDER BY problem_id")]
        fm, fd = _frozen(con)
        model_id, decode_hash = model_id or fm, decode_hash or fd
        ix = {p: i for i, p in enumerate(pids)}
        cols = {int(a): np.full(len(pids), -1, dtype=float) for a in arms}
        for a in arms:
            if model_id is not None and decode_hash is not None:
                rows = con.execute("SELECT problem_id, passed FROM executions WHERE arm_id = ? AND model_id = ? "
                                   "AND decode_hash = ? AND sample_idx = 0", (int(a), model_id, decode_hash)).fetchall()
            else:
                rows = con.execute("SELECT problem_id, passed FROM executions WHERE arm_id = ? AND sample_idx = 0",
                                   (int(a),)).fetchall()
            for p, v in rows:
                if p in ix:
                    cols[int(a)][ix[p]] = float(v)
        meta = {"model_id": model_id, "decode_hash": decode_hash}
    finally:
        con.close()
    return pids, cols, meta


def n3_diagnostic(db_path) -> dict:
    """N3 flips from a stored database. The bound subset is the problems where arms 16, 17 and 18
    (and A0) are all recorded: 513 problems on the stored 7B database."""
    arms = [0, *N3_OVERALL_ARMS, *N3_BOUND_ARMS]
    pids, cols, meta = load_db_columns(db_path, arms)
    bound_mask = (cols[0] >= 0)
    for a in N3_BOUND_ARMS:
        bound_mask = bound_mask & (cols[a] >= 0)
    out = n3_from_columns(cols, bound_mask=bound_mask)
    out["source_db"] = Path(db_path).name
    out["frozen_model_id"] = meta["model_id"]
    out["frozen_decode_hash"] = meta["decode_hash"]
    return out


# real evaluation
def _sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embedding_check(vectors: np.ndarray, pids: list[str], freeze_json: Path = FREEZE_EMB_JSON) -> dict:
    """Replicates `router_n.py`'s checksum exactly (sha256 of the hex text of the float32 bytes),
    and compares it and the ids checksum with the freeze record."""
    vec = np.asarray(vectors, dtype=np.float32)
    got = {"vectors_sha256": _sha_text(vec.tobytes().hex()), "ids_sha256": _sha_text("\n".join(pids)),
           "questions": int(len(pids)), "dim": int(vec.shape[1]) if vec.ndim == 2 else None}
    check = {"computed": got, "freeze_file": str(freeze_json.relative_to(DEMO)) if freeze_json.is_relative_to(DEMO) else freeze_json.name}
    if freeze_json.exists():
        frozen = json.loads(freeze_json.read_text())
        check.update({"expected_vectors_sha256": frozen.get("vectors_sha256"),
                      "expected_ids_sha256": frozen.get("ids_sha256"),
                      "vectors_exact_match": got["vectors_sha256"] == frozen.get("vectors_sha256"),
                      "ids_exact_match": got["ids_sha256"] == frozen.get("ids_sha256")})
        if check["vectors_exact_match"] and check["ids_exact_match"]:
            check["status"] = "exact match"
        elif check["ids_exact_match"]:
            check["status"] = "float-rounding delta (ids match, vector bytes differ)"
        else:
            check["status"] = "mismatch (ids differ)"
    else:
        check["status"] = "no freeze record to compare with"
    return check


def compute_question_embeddings(prompts: list[str]) -> tuple[np.ndarray, dict]:
    """Experiment N's pinned encoder (bge-small-en-v1.5 at 5c38ec7c, ONNX on CPU, 1 thread)."""
    try:
        from analysis.whole_document.part_e import Encoder
        enc = Encoder()
    except ImportError as exc:
        raise SystemExit(f"the real embedding evaluation needs onnxruntime==1.22.0 and the encoder stack "
                         f"({exc}); install the onnx extra or use "
                         f"--synthetic / --n3-only, which need no onnxruntime") from exc
    vectors = np.stack([enc.encode_query(prompt) for prompt in prompts]).astype(np.float32)
    return vectors, enc.identity


def _load_n_matrix(db_path, model: str, pids_all: list[str]):
    """Complete (pids, R, labels) for one Experiment N model database: the model's frozen condition
    map (A0 + its real arms) when available, else the direct arms 0..6 at the frozen decode hash."""
    freeze_conditions = paths.DS1000 / "freeze" / model / "conditions.jsonl"
    if freeze_conditions.exists():
        from analysis.ds1000.analyse_n import PAIRS
        from analysis.ds1000.freeze_n import ARM_OF
        labels = ["A0"] + [f"R{a}" for a in PAIRS[model]]
        arm_ids = [ARM_OF[c] for c in labels]
        _pids, cols, _meta = load_db_columns(db_path, arm_ids)
        full = np.column_stack([cols[a] for a in arm_ids])
    else:
        labels = ["A0"] + [f"R{a}" for a in range(1, 7)]
        arm_ids = list(range(7))
        _pids, cols, _meta = load_db_columns(db_path, arm_ids)
        full = np.column_stack([cols[a] for a in arm_ids])
    if _pids != pids_all:
        raise ValueError("question and outcome IDs differ")
    keep = full.min(axis=1) >= 0
    return [p for p, k in zip(pids_all, keep) if k], full[keep], labels


def load_arrays(matrix_csv: Path, embeddings_npy: Path, embedding_ids: Path | None = None):
    """Join vectors and outcomes by ID, retaining the SQLite audit's ORDER BY problem_id."""
    rows = keyed_csv(matrix_csv)
    ids = sorted(rows)
    order = list(keyed_csv(embedding_ids, ids=ids)) if embedding_ids else ids
    vectors = np.load(embeddings_npy, allow_pickle=False)
    if (not isinstance(vectors, np.ndarray) or vectors.shape != (len(ids), 384)
            or vectors.dtype.kind != "f" or not np.isfinite(vectors).all()
            or np.any(np.abs(vectors) > np.finfo(np.float32).max)):
        raise ValueError("expected one finite 384-dimensional vector per task")
    index = {p: i for i, p in enumerate(order)}
    return ids, vectors[[index[p] for p in ids]].astype(np.float32), rewards({p: rows[p] for p in ids})


def evaluate_on_arrays(matrix_csv: Path, embeddings_npy: Path, *, embedding_ids: Path | None = None,
                       folds: Path | None = None, freeze_json: Path | None = None, reps: int = REPS) -> dict:
    """Whole-document fits using local numeric files only, with no model import or database connection."""
    ids, vectors, R = load_arrays(matrix_csv, embeddings_npy, embedding_ids)
    if freeze_json is not None and not freeze_json.is_file():
        raise FileNotFoundError(freeze_json)
    check = embedding_check(vectors, ids, freeze_json or FREEZE_EMB_JSON)
    if check.get("ids_exact_match") is False or check.get("vectors_exact_match") is False:
        raise ValueError("compact embedding IDs or vectors differ from the freeze")
    rate = float(R[:, 0].mean())
    if len(ids) != 1000 or abs(rate - STORED_A0_PASS) > 1e-9:
        raise ValueError("expected the 1,000-task whole-document matrix with A0 = 44.1%")
    outer, inner, groups = load_frozen_folds(ids, folds)
    validation = validate_no_leakage(outer, inner, groups)
    if (validation["n_groups"] != 450 or validation["outer_folds"] != list(range(K_FOLDS))
            or any(set(row) != {-1, 0, 1, 2} for row in inner)):
        raise ValueError("expected the 450-group, five-outer/three-inner fold design")
    labels = ["A0"] + [f"R{a}" for a in range(1, 7)]
    return {"matrix_csv": Path(matrix_csv).name, "embeddings_npy": Path(embeddings_npy).name,
            "embedding_check": check, "n_problems": len(ids), "arm_labels": labels,
            "a0_check": {"observed_pass_rate": rate, "n_with_a0": len(ids),
                         "expected_pass_rate": STORED_A0_PASS, "matches_44.1%": True},
            "n_closure_groups": validation["n_groups"], "leakage_validation": validation,
            "per_arm_pass_rate": dict(zip(labels, R.mean(axis=0).tolist())),
            "variants": run_router_variants(vectors, R, outer, inner, groups, reps=reps)}


def evaluate_on_db(db_path, *, reps: int = REPS, verify_a0: bool = False, n_model: str | None = None) -> dict:
    """Embeddings + checksum, outcome matrix, frozen folds, and all four router variants for one DB."""
    pids, prompts = load_questions(db_path)
    vectors, identity = compute_question_embeddings(prompts)
    check = embedding_check(vectors, pids)
    if n_model is None:
        _p, cols, meta = load_db_columns(db_path, list(range(7)))
        full = np.column_stack([cols[a] for a in range(7)])
        labels = ["A0"] + [f"R{a}" for a in range(1, 7)]
        a0_all = full[:, 0][full[:, 0] >= 0]
        a0_check = {"observed_pass_rate": float(a0_all.mean()) if len(a0_all) else None,
                    "n_with_a0": int(len(a0_all)), "expected_pass_rate": STORED_A0_PASS if verify_a0 else None}
        if verify_a0:
            a0_check["matches_44.1%"] = bool(len(a0_all) and abs(float(a0_all.mean()) - STORED_A0_PASS) < 1e-9)
            if not a0_check["matches_44.1%"]:
                raise ValueError(f"stored database A0 pass rate is {a0_check['observed_pass_rate']}, expected "
                                 f"{STORED_A0_PASS} (44.1%); refusing to score the wrong matrix")
        keep = full.min(1) >= 0
        kp, R = [p for p, k in zip(pids, keep) if k], full[keep]
    else:
        kp, R, labels = _load_n_matrix(db_path, n_model, pids)
        _p, _cols, meta = load_db_columns(db_path, [0])
        a0_check = {"observed_pass_rate": float(R[:, 0].mean()), "n_with_a0": int(len(R)), "expected_pass_rate": None}
    outer, inner, groups = load_frozen_folds(kp)
    validation = validate_no_leakage(outer, inner, groups)
    return {"source_db": Path(db_path).name, "model": n_model, "frozen_model_id": meta["model_id"],
            "frozen_decode_hash": meta["decode_hash"], "encoder": identity,
            "embedding_check": check, "a0_check": a0_check, "arm_labels": labels,
            "n_problems": int(len(kp)), "n_questions_in_db": int(len(pids)),
            "n_closure_groups": int(validation["n_groups"]), "leakage_validation": validation,
            "per_arm_pass_rate": {labels[a]: float(R[:, a].mean()) for a in range(R.shape[1])},
            "variants": run_router_variants(vectors[[pids.index(p) for p in kp]], R, outer, inner, groups, reps=reps)}


# reporting
def _fmt_pct(x) -> str:
    return "-" if x is None else f"{100 * x:.2f}%"


def _fmt_pp(x) -> str:
    return "-" if x is None else f"{x:+.2f}"


def _variant_rows(variants: dict) -> list[str]:
    lines = ["| variant | held-out pass | best-fixed pass | diff vs best-fixed (pp) [95% CI] | chosen hyper per outer fold | mean log-loss | arm selections |",
             "|---|---|---|---|---|---|---|"]
    for name, v in variants.items():
        paired = v["paired_vs_best_fixed"]
        ci = paired.get("ci_pp")
        diff = f"{paired.get('diff_pp', float('nan')):+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}]" if ci else "-"
        hyper = ", ".join(str(x) for x in v["chosen_hyperparameters"])
        counts = ", ".join(f"{a}:{c}" for a, c in v["arm_selection_counts"].items() if c)
        lines.append(f"| {name} | {_fmt_pct(v['held_out_pass_rate'])} | {_fmt_pct(v['best_fixed_pass_rate'])} | {diff} | {hyper} | "
                     f"{'-' if v['mean_heldout_logloss'] is None else format(v['mean_heldout_logloss'], '.4f')} | {counts} |")
        ref = v.get("fixed_C_0.1_raw_reference")
        if ref:
            rp = ref["paired_vs_best_fixed"]
            rci = rp.get("ci_pp")
            rdiff = f"{rp.get('diff_pp', float('nan')):+.2f} [{rci[0]:+.2f}, {rci[1]:+.2f}]" if rci else "-"
            lines.append(f"| raw_l2_extended_c · fixed C=0.1 reference | {_fmt_pct(ref['held_out_pass_rate'])} | "
                         f"{_fmt_pct(ref['best_fixed_pass_rate'])} | {rdiff} | 0.1 (all folds) | "
                         f"{format(ref['mean_heldout_logloss'], '.4f')} | "
                         f"{', '.join(f'{a}:{c}' for a, c in ref['arm_selection_counts'].items() if c)} |")
    return lines


def render_markdown(result: dict) -> str:
    lines = ["# Router sensitivity and changes in verdicts",
             "",
             f"Paired intervals are closure-group bootstrap 95% CIs ({result.get('bootstrap_reps')} reps, seed {BOOT_SEED}).",
             ""]
    syn = result.get("synthetic")
    if syn:
        p = syn["params"]
        lines += [f"## Synthetic 384-D calibration (n={p['n']}, A={p['n_arms']}, seed {p['seed']}, spectrum ∝ j^−{p['alpha']})",
                  f"True oracle gain over the best fixed arm: **{p['oracle_gain_pp']:+.2f} pp** "
                  f"(true best fixed arm {p['true_best_fixed_arm']}).", ""]
        lines += _variant_rows(syn["variants"]) + [""]
    for key, title in (("real_stored_7b", "Real stored 7B evaluation (arms 0–6)"),
                       ("real_n_db", "Real Experiment N database evaluation")):
        sec = result.get(key)
        if not sec:
            continue
        source = sec.get("source_db", sec.get("matrix_csv"))
        lines += [f"## {title}", f"Input `{source}`, {sec['n_problems']} complete problems, "
                  f"{sec['n_closure_groups']} closure groups. A0 check: {_fmt_pct(sec['a0_check']['observed_pass_rate'])}"
                  + (f" (expected 44.10%: {'match' if sec['a0_check'].get('matches_44.1%') else 'see JSON'})."
                     if sec["a0_check"].get("expected_pass_rate") is not None else "."),
                  f"Embedding checksum vs freeze record: {sec['embedding_check']['status']}.", ""]
        lines += _variant_rows(sec["variants"]) + [""]
    for key in ("n3_stored", "n3_n_db"):
        n3 = result.get(key)
        if not n3:
            continue
        lines += [f"## N3 flip-rate diagnostic ({n3['source_db']})",
                  f"A0 pass rate {_fmt_pct(n3['a0_pass_rate'])} over {n3['n_problems']} problems. "
                  "Fix/break/flip rates are shares of the paired problems.", "",
                  "| arm | n | arm pass | fix | break | total flips | breaks/fixes |",
                  "|---|---|---|---|---|---|---|"]
        for a, s in n3["arms_vs_a0"].items():
            ratio = "-" if s["break_to_fix_ratio"] is None else f"{s['break_to_fix_ratio']:.2f}"
            lines.append(f"| {a} | {s['n']} | {_fmt_pct(s['arm_pass_rate'])} | {_fmt_pct(s['fix_rate_0_to_1'])} | "
                         f"{_fmt_pct(s['break_rate_1_to_0'])} | {_fmt_pct(s['flip_rate'])} | {ratio} |")
        b = n3["bound"]
        lines += ["", f"Task-D bound problems: {b['n_bound_problems']} "
                  f"(A0 pass {_fmt_pct(b.get('a0_pass_rate'))}).", "",
                  "| bound arm | n | arm pass | fix | break | total flips | breaks/fixes |",
                  "|---|---|---|---|---|---|---|"]
        for a, s in b["arms_vs_a0"].items():
            ratio = "-" if s["break_to_fix_ratio"] is None else f"{s['break_to_fix_ratio']:.2f}"
            lines.append(f"| {a} | {s['n']} | {_fmt_pct(s['arm_pass_rate'])} | {_fmt_pct(s['fix_rate_0_to_1'])} | "
                         f"{_fmt_pct(s['break_rate_1_to_0'])} | {_fmt_pct(s['flip_rate'])} | {ratio} |")
        if b.get("same_library_minus_other_library_flip_pp") is not None:
            lines += ["", f"Same-library minus other-library placebo total flip rate on the bound problems: "
                      f"**{b['same_library_minus_other_library_flip_pp']:+.2f} pp**."]
        lines.append("")
    lines += ["## Reading", "",
              "- `orig_std_c01_10` pegging C = 0.1 in every fold is the floor defect made visible: the "
              "inner-CV optimum for the standardised 384-D features can sit below the frozen grid, and "
              "the tables above show the consequence in each setting.",
              "- The synthetic benchmark separates the packaging from the signal: with a known linear signal "
              "the raw variants recover a positive gain while the frozen packaging does not (see its table).",
              "- N3's bound comparison (arms 17 vs 18) is the perturbation-variance check: any excess flips "
              "for same-library placebo text over other-library placebo text is variance from irrelevant "
              "same-library context, not from correct content.", ""]
    return "\n".join(lines)


def write_outputs(result: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "n_router_sensitivity.json"
    md_path = out_dir / "n_router_sensitivity.md"
    json_path.write_text(json.dumps(result, indent=1, sort_keys=True, default=float) + "\n")
    md_path.write_text(render_markdown(result) + "\n")
    return json_path, md_path


# CLI
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--synthetic", action="store_true", help="run the synthetic 384-D calibration benchmark")
    ap.add_argument("--matrix-csv", type=Path, help="whole-document problem_id,R0,...,R6 outcomes")
    ap.add_argument("--embeddings-npy", type=Path, help="384-D vectors in sorted ID order unless --embedding-ids is set")
    ap.add_argument("--embedding-ids", "--task-index", type=Path, help="CSV with problem_id in vector row order")
    ap.add_argument("--folds", type=Path, help="compact input folds.csv")
    ap.add_argument("--embedding-freeze", type=Path, help="compact vector and ID checksums")
    ap.add_argument("--stored-db", type=Path, default=None, help="stored full-run adaptcode.db (arms 0-6, frozen decode)")
    ap.add_argument("--n-db", type=Path, default=None, help="an Experiment N model database")
    ap.add_argument("--model", choices=("qwen-7b", "qwen-1.5b", "qwen-14b"), default=None,
                    help="model of --n-db (required with --n-db)")
    ap.add_argument("--n3-only", action="store_true", help="only the N3 flip diagnostic (no embeddings/router)")
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT, help=f"output directory (default {DEFAULT_OUT})")
    ap.add_argument("--reps", type=int, default=REPS, help=f"closure-group bootstrap reps (default {REPS})")
    args = ap.parse_args(argv)
    if args.reps < 1:
        ap.error("--reps must be positive")
    if bool(args.matrix_csv) != bool(args.embeddings_npy):
        ap.error("--matrix-csv and --embeddings-npy are required together")
    if (args.embedding_ids or args.folds or args.embedding_freeze) and not args.matrix_csv:
        ap.error("compact input options require --matrix-csv and --embeddings-npy")
    if args.matrix_csv and (args.stored_db or args.n3_only):
        ap.error("the compact router cannot be combined with --stored-db or --n3-only")
    if args.embedding_freeze and not args.embedding_freeze.is_file():
        ap.error("missing --embedding-freeze file")
    if args.n_db is not None and args.model is None:
        ap.error("--n-db requires --model")
    if args.model is not None and args.n_db is None:
        ap.error("--model is only used together with --n-db")
    if args.n3_only and args.stored_db is None and args.n_db is None:
        ap.error("--n3-only requires --stored-db or --n-db")
    if not (args.synthetic or args.stored_db or args.n_db or args.matrix_csv):
        ap.error("choose compact inputs, --synthetic, --stored-db or --n-db")

    result = {"audit": "Experiment N router sensitivity and N3 flip diagnostic (non-destructive)",
              "variants": list(VARIANT_NAMES),
              "grids": {"orig_C": list(ORIG_C_GRID), "extended_C": list(EXTENDED_C_GRID),
                        "contrast_ridge_lambda": list(RIDGE_LAM_GRID)},
              "bootstrap_reps": args.reps, "bootstrap_seed": BOOT_SEED,
              "folds_file": "results/whole_document/folds.csv"}
    if args.synthetic:
        result["synthetic"] = synthetic_benchmark(reps=args.reps)
    if args.matrix_csv:
        if args.folds:
            result["folds_file"] = args.folds.name
        result["real_stored_7b"] = evaluate_on_arrays(
            args.matrix_csv, args.embeddings_npy, embedding_ids=args.embedding_ids, folds=args.folds,
            freeze_json=args.embedding_freeze, reps=args.reps)
    if args.stored_db is not None and not args.n3_only:
        result["real_stored_7b"] = evaluate_on_db(args.stored_db, reps=args.reps, verify_a0=True)
    if args.n_db is not None and not args.n3_only:
        result["real_n_db"] = evaluate_on_db(args.n_db, reps=args.reps, n_model=args.model)
    if args.stored_db is not None:
        result["n3_stored"] = n3_diagnostic(args.stored_db)
    if args.n_db is not None:
        result["n3_n_db"] = n3_diagnostic(args.n_db)
    json_path, md_path = write_outputs(result, args.out_dir)
    print(json.dumps({"json": str(json_path), "markdown": str(md_path),
                      "sections": [k for k in ("synthetic", "real_stored_7b", "real_n_db", "n3_stored", "n3_n_db") if k in result]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
