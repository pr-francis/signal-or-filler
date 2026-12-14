"""Candidate-aware extension of the whole-document routing experiment.

Use ``python -m analysis.whole_document.run_extension --help``. The per-task
input includes the original policies' held-out passes.
"""

from __future__ import annotations

from functools import partial
import csv
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from adaptcode.evaluation.hashing import file_sha
from adaptcode.routing import learners as Lr
from analysis.whole_document.freeze_inputs import RoutingData, arguments, keyed_csv, rewards
from analysis.whole_document.run_g import cpu_now

SEED = 20261103
FEAT_SHA = "72aa57d555e4b0aad997dce8ea004fc9f9ba7f3c5df1555d3a1ca52bf19a275b"
FIELDS = [
    f"{s}_{f}"
    for s in ("docs", "stackoverflow", "github")
    for f in (
        "libmatch_top1",
        "libmatch_share5",
        "api_overlap_top1",
        "log_score_top1",
        "retained_share_top1",
        "over_prefix_top1",
        "absent_share5",
    )
]


def tune_job(data, XF, TUNE_SEEDS, job):
    R, outer, inner = data.R, data.outer, data.inner
    f, lam, v = job
    train = np.flatnonzero(outer != f)
    tot = 0.0
    for s in TUNE_SEEDS:
        order = np.random.default_rng([SEED, 3, f, s]).permutation(train)
        for j in range(3):
            itr = order[inner[f][order] != j]
            iva = np.flatnonzero(inner[f] == j)
            b, _ = Lr.one_pass("lints", {"lam": lam, "v": v}, XF[f], R, itr, seed=s)
            tot += R[iva, Lr.decide(Lr.greedy_scores(b, XF[f][iva]))].sum()
    return f, lam, v, tot


def ss_job(data, XF, job):
    R, outer = data.R, data.outer
    f, s, name, params = job
    train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
    order = np.random.default_rng([SEED, 3, f, s]).permutation(train)
    b, _ = Lr.one_pass(name, params, XF[f], R, order, seed=s)
    return f, s, name, test, Lr.decide(Lr.greedy_scores(b, XF[f][test]))


def load_retrieval_features(path: Path, pids: list[str], *, verify: bool = False) -> np.ndarray:
    if verify and file_sha(path) != FEAT_SHA:
        raise ValueError("retrieval features differ from the frozen extension")
    rows = keyed_csv(path, ids=pids)
    if not set(FIELDS) <= rows[pids[0]].keys():
        raise ValueError("missing retrieval feature columns")
    features = np.array([[float(rows[pid][name]) for name in FIELDS] for pid in pids])
    if not np.isfinite(features).all():
        raise ValueError("nonfinite retrieval feature")
    return features


def fold_features(X: np.ndarray, F: np.ndarray, outer: np.ndarray, fold: int) -> np.ndarray:
    """Min-max scale the retrieval fields using this outer fold's training tasks only."""
    train = F[outer != fold]
    lo, hi = train.min(0), train.max(0)
    span = np.where(hi > lo, hi - lo, 1.0)
    return np.hstack([X, np.clip((F - lo) / span, 0, 1)])


def estimate(data: RoutingData, orig: dict, F: np.ndarray, *, workers: int = 4, quick: bool = False, log=print) -> dict:
    """Fit the extended policies with training-fold-only feature scaling."""
    pids, R, X, outer, inner = data.pids, data.R, data.X, data.outer, data.inner
    N, A = R.shape
    if set(orig) != set(pids) or not np.array_equal(rewards({p: orig[p] for p in pids}), R):
        raise ValueError("baseline outcomes differ from the routing matrix")
    for p, fold in zip(pids, outer):
        if (orig[p].get("closure_group", data.label[p]) != data.label[p]
                or int(orig[p].get("outer_fold", fold)) != fold):
            raise ValueError("baseline predictions use a different held-out design")
    if F.shape != (N, len(FIELDS)) or not np.isfinite(F).all():
        raise ValueError("expected one finite 21-dimensional retrieval vector per task")
    SEEDS, TUNE_SEEDS, B = (range(2), range(1), 500) if quick else (range(20), range(5), 10_000)
    T0 = time.perf_counter()
    cpu_start = cpu_now()
    gidx, gn, W, WN = data.bootstrap(B)
    G = len(gn)

    policies = ("FI supervised", "FI LinUCB", "FI LinTS", "ML supervised", "ML LinUCB", "ML LinTS",
                "SS LinUCB", "SS LinTS")
    baseline = {}
    for policy in ("FI best fixed", *policies):
        field = f"{policy} | held-out pass"
        try:
            y = np.array([float(orig[p][field]) for p in pids])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"expected the G output column {field}") from exc
        if not ((y >= 0) & (y <= 1)).all():
            raise ValueError(f"invalid pass rate for {policy}")
        baseline[policy] = y

    def ci(d):
        vals = (W @ np.bincount(gidx, d, minlength=G)) / WN
        return 100 * float(d.mean()), 100 * float(np.percentile(vals, 2.5)), 100 * float(np.percentile(vals, 97.5))

    XF = {f: fold_features(X, F, outer, f) for f in range(5)}
    log(f"Experiment G extension (amendment 1), run {time.strftime('%Y-%m-%d %H:%M:%S %Z')}")
    log(f"{N} tasks, context {XF[0].shape[1]} values (14 query + {len(FIELDS)} retrieval fields)")

    choices: dict[str, np.ndarray] = {}
    infos: dict[str, list] = {}

    def batch(regime, seeds):
        for n in ("supervised", "LinUCB", "LinTS"):
            choices[f"{regime} {n} +R"] = np.empty((len(seeds), N), int)
            infos[f"{regime} {n} +R"] = []
        for si, s in enumerate(seeds):
            for f in range(5):
                train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
                obs = (
                    Lr.full_information(R, train)
                    if regime == "FI"
                    else Lr.uniform_log(R, train, np.random.default_rng([SEED, 2, f, s]))
                )
                Xf = XF[f]
                sc, info, _ = Lr.fit_supervised(Xf, obs, inner[f])
                choices[f"{regime} supervised +R"][si, test] = Lr.decide(sc(Xf[test]))
                infos[f"{regime} supervised +R"].append(
                    {"fold": f, "seed": s, "C": info["C"], "fallbacks": info["fallbacks"]}
                )
                sc, _ = Lr.fit_linucb(Xf, obs)
                choices[f"{regime} LinUCB +R"][si, test] = Lr.decide(sc(Xf[test]))
                sc, info, _ = Lr.fit_lints_tuned(Xf, obs, inner[f])
                choices[f"{regime} LinTS +R"][si, test] = Lr.decide(sc(Xf[test]))
                infos[f"{regime} LinTS +R"].append({"fold": f, "seed": s, "lam": info["lam"]})

    c0 = time.process_time()
    batch("FI", [None])
    batch("ML", list(SEEDS))
    cpu_batch = time.process_time() - c0

    with ProcessPoolExecutor(workers) as pool:
        res = list(
            pool.map(
                partial(tune_job, data, XF, TUNE_SEEDS),
                [(f, lam, v) for f in range(5) for lam in Lr.LAM_GRID for v in Lr.V_GRID],
            )
        )
        tuned = {}
        for f in range(5):
            cand = [(t, lam, -v) for ff, lam, v, t in res if ff == f]
            best = max(c[0] for c in cand)
            top = sorted([c for c in cand if c[0] == best], key=lambda c: (c[1], c[2]), reverse=True)[0]
            tuned[f] = {"lam": top[1], "v": -top[2]}
        jobs = [
            (f, s, n, tuned[f] if n == "lints" else {"alpha": 1.0})
            for s in SEEDS
            for f in range(5)
            for n in ("linucb", "lints")
        ]
        out = list(pool.map(partial(ss_job, data, XF), jobs))
    for key, nm in (("linucb", "SS LinUCB +R"), ("lints", "SS LinTS +R")):
        choices[nm] = np.empty((len(SEEDS), N), int)
    for f, s, name, test, ch in out:
        choices["SS LinUCB +R" if name == "linucb" else "SS LinTS +R"][list(SEEDS).index(s), test] = ch
    cpu_total = cpu_now() - cpu_start

    ref = baseline["FI best fixed"]
    log(
        f"\nFI supervised +R chosen C per fold: {[i['C'] for i in infos['FI supervised +R']]}; "
        f"FI LinTS +R lam per fold: {[i['lam'] for i in infos['FI LinTS +R']]}; SS LinTS +R (lam, v): {tuned}"
    )
    log(f"ML supervised +R C choices: { {c: sum(i['C'] == c for i in infos['ML supervised +R']) for c in Lr.C_GRID} }")
    log(
        f"\n{'policy':22} {'pass %':>7}  {'minus the same learner without R fields':>40}  {'minus best fixed (FI)':>28}  "
        f"shares of actions 0-6"
    )
    rows = []
    for policy in policies:
        nm = policy + " +R"
        y = R[np.arange(N)[None, :], choices[nm]].mean(0)
        base = baseline[policy]
        d_o, d_b = ci(y - base), ci(y - ref)
        share = np.bincount(choices[nm].ravel(), minlength=A) / choices[nm].size
        log(
            f"{nm:22} {100 * y.mean():7.2f}  {d_o[0]:+8.2f} [{d_o[1]:+6.2f}, {d_o[2]:+6.2f}]{'':14}  "
            f"{d_b[0]:+7.2f} [{d_b[1]:+6.2f}, {d_b[2]:+6.2f}]  " + " ".join(f"{v:.2f}" for v in share)
        )
        rows.append(
            {
                "policy": nm,
                "pass": float(y.mean()),
                "vs_original_pp": d_o,
                "vs_best_fixed_pp": d_b,
                "per_fold_vs_best_fixed_pp": [100 * float((y - ref)[outer == f].mean()) for f in range(5)],
                "action_shares": share.tolist(),
                "y": y.tolist(),
            }
        )
    prim = rows[0]["vs_best_fixed_pp"]
    gate = (
        "worth a frozen routing test on fresh data"
        if prim[0] >= 1 and prim[1] > 0
        else "stop this formulation (upper limit below 1 point)"
        if prim[2] < 1
        else "inconclusive"
    )
    log(
        f"\nsection 8 gate applied descriptively to FI supervised +R minus best fixed: {prim[0]:+.2f} "
        f"[{prim[1]:+.2f}, {prim[2]:+.2f}] -> {gate}"
    )
    log(f"per outer fold: {[round(x, 2) for x in rows[0]['per_fold_vs_best_fixed_pp']]}")
    fx = int((np.array(rows[0]["y"]) > ref).sum())
    br = int((np.array(rows[0]["y"]) < ref).sum())
    log(f"fixes {fx}, breaks {br} against best fixed")
    log(
        f"\nCPU seconds: batch regimes {cpu_batch:.1f}, total with workers {cpu_total:.1f}; wall {time.perf_counter() - T0:.0f} s; "
        f"model calls 0"
    )
    summary = {
        "fields": FIELDS,
        "rows": [{k: v for k, v in r.items() if k != "y"} for r in rows],
        "gate": gate,
        "fixes_breaks_fi_supervised": [fx, br],
        "ss_lints_tuning": {str(k): v for k, v in tuned.items()},
        "infos": infos,
        "cpu_seconds": cpu_total,
    }
    return {"summary": summary, "rows": rows}


def main(argv=None):
    args, data = arguments(extension=True, argv=argv)
    orig = keyed_csv(args.per_task, ids=data.pids)
    F = load_retrieval_features(args.retrieval_features, data.pids, verify=data.freeze is not None)
    result = estimate(data, orig, F, workers=args.workers, quick=args.quick)
    summary, rows = result["summary"], result["rows"]
    summary["features_sha256"] = file_sha(args.retrieval_features)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "extension.json").write_text(json.dumps(summary, indent=1, default=float) + "\n")
    outer, pids = data.outer, data.pids
    with open(args.out / "extension_per_task.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["problem_id", "outer_fold"] + [f"{r['policy']} | held-out pass" for r in rows])
        for i, p in enumerate(pids):
            w.writerow([p, int(outer[i])] + [round(r["y"][i], 4) for r in rows])


if __name__ == "__main__":
    main()
