"""Whole-document routing and bandit audit on compact inputs or a read-only database.

Use ``python -m analysis.whole_document.run_g --help``. A quick run reduces
resamples and seeds and is suitable only for checking the pipeline.
"""

from __future__ import annotations

from contextlib import closing
from functools import partial
import csv
import json
import resource
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

import bandits
from adaptcode.evaluation.hashing import file_sha
from adaptcode.routing import learners as Lr
from adaptcode.routing.groups import make_folds
from analysis.whole_document.freeze_inputs import RoutingData, arguments, keyed_csv

SEED = 20261103
ARM_NAMES = ["none", "docs-1", "docs-5", "SO-1", "SO-5", "GitHub-1", "GitHub-5"]


def cpu_now():
    s, c = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return s.ru_utime + s.ru_stime + c.ru_utime + c.ru_stime


def wrap2(fn):
    return lambda X_, o, inn: fn(X_, o)


def sup(X_, o, inn):
    s, info, _ = Lr.fit_supervised(X_, o, inn)
    return s, {k: v for k, v in info.items()}


def lts(X_, o, inn):
    s, info, _ = Lr.fit_lints_tuned(X_, o, inn)
    return s, info


BATCH = {
    "best fixed": wrap2(Lr.fit_best_fixed),
    "per-library best": wrap2(Lr.fit_per_library),
    "supervised": sup,
    "LinUCB": wrap2(Lr.fit_linucb),
    "LinTS": lts,
    "CTS": wrap2(Lr.fit_cts),
}


def fi_contrast(Xuse, Ruse, outer_use, inner_use, learners=("supervised",), log_seeds=()):
    """Held-out gain over best fixed (full labels) for full-information learners, and for matched-log
    learners averaged over the given log seeds (gain over the matched-log best fixed)."""
    out = {}
    for regime, seeds in (("FI", (None,)), ("ML", tuple(log_seeds))):
        if not seeds:
            continue
        acc = {n: np.zeros(len(Ruse)) for n in ("best fixed",) + tuple(learners)}
        for s in seeds:
            for f in range(5):
                train, test = np.flatnonzero(outer_use != f), np.flatnonzero(outer_use == f)
                obs = (
                    Lr.full_information(Ruse, train)
                    if regime == "FI"
                    else Lr.uniform_log(Ruse, train, np.random.default_rng([SEED, 2, f, s]))
                )
                for n in acc:
                    sc = BATCH[n](Xuse, obs, inner_use[f])[0]
                    acc[n][test] += Ruse[test, Lr.decide(sc(Xuse[test]))]
        for n in learners:
            out[f"{regime} {n}"] = 100 * float((acc[n] - acc["best fixed"]).mean() / len(seeds))
    return out


def ss_job(data, job):
    X, R, outer = data.X, data.R, data.outer
    f, s, name, params = job
    train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
    order = np.random.default_rng([SEED, 3, f, s]).permutation(train)
    b, arms = Lr.one_pass(name, params, X, R, order, seed=s)
    greedy = Lr.decide(Lr.greedy_scores(b, X[test]))
    draw = np.array([b.select(X[i]) for i in test]) if name == "lints" else None
    uniq = len(set(zip(order.tolist(), arms.tolist())))
    return f, s, name, test, greedy, draw, uniq, len(order)


def tune_job(data, TUNE_SEEDS, job):
    X, R, outer, inner = data.X, data.R, data.outer, data.inner
    f, lam, v = job
    train = np.flatnonzero(outer != f)
    vals = []
    for s in TUNE_SEEDS:
        full_order = np.random.default_rng([SEED, 3, f, s]).permutation(train)
        for j in range(3):
            itr = full_order[inner[f][full_order] != j]
            iva = np.flatnonzero(inner[f] == j)
            b, _ = Lr.one_pass("lints", {"lam": lam, "v": v}, X, R, itr, seed=s)
            vals.append(R[iva, Lr.decide(Lr.greedy_scores(b, X[iva]))].sum())
    return f, lam, v, float(np.sum(vals))


def hist_job(data, job):
    X, R = data.X, data.R
    N, A = R.shape
    name, s, fold_arr = job
    params = {"alpha": 1.0} if name == "linucb" else {}
    res, arms_out = np.empty(N, int), np.empty(N, int)
    stats = []
    for f in range(5):
        tr, te = np.flatnonzero(fold_arr != f), np.flatnonzero(fold_arr == f)
        b = bandits.make(name, n_arms=A, seed=s, **params)
        order_rng = np.random.default_rng([s, f])
        seen, steps = set(), 0
        for _ in range(10):
            for i in order_rng.permutation(tr):
                a = b.select(X[i])
                b.update(X[i], a, R[i, a])
                seen.add((int(i), int(a)))
                steps += 1
        for i in te:
            arms_out[i] = b.greedy(X[i])
            res[i] = R[i, arms_out[i]]
        pc = float((b.S + b.F).sum()) if name == "cts" else None
        stats.append({"fold": f, "unique": len(seen), "steps": steps, "pseudo_counts": pc, "n_train": len(tr)})
    return name, s, res, arms_out, stats


def bench(fn, n=10_000):
    ts = np.empty(n)
    for k in range(n):
        t = time.perf_counter_ns()
        fn()
        ts[k] = time.perf_counter_ns() - t
    return float(np.median(ts) / 1000)


def database_costs(db: Path) -> dict:
    """Optional timing and token statistics require the original exchanges."""
    import sqlite3
    from adaptcode.l1.features import features

    with closing(sqlite3.connect(db.resolve().as_uri() + "?mode=ro", uri=True)) as con:
        con.row_factory = sqlite3.Row
        frozen = {"model": dict(con.execute("SELECT key, value FROM config"))}
        qs = [r["prompt"] for r in con.execute("SELECT prompt FROM problems ORDER BY problem_id")]
        t0 = time.perf_counter()
        for q in qs:
            features(q)
        feat_ms = (time.perf_counter() - t0) / len(qs) * 1000

        g = con.execute(
            "SELECT avg(g.gen_ms), sum(g.tokens_in), sum(g.tokens_out), count(*) FROM conditions c JOIN generations g "
            "ON g.prompt_hash = c.prompt_hash AND g.model_id = c.model_id AND g.sample_idx = c.sample_idx "
            "WHERE c.arm_id BETWEEN 0 AND 6 AND c.sample_idx = 0 AND c.model_id = ? AND c.decode_hash = ?",
            (frozen["model"]["frozen_model_id"], frozen["model"]["frozen_decode_hash"]),
        ).fetchone()
        e = con.execute(
            "SELECT avg(exec_ms) FROM reward_matrix JOIN executions USING (problem_id, arm_id, model_id) "
            "WHERE executions.sample_idx = 0"
        ).fetchone()[0]
    return {
        "features_per_question_ms": feat_ms,
        "stored_sandbox_mean_exec_ms": e,
        "stored_generation": {"mean_gen_ms_per_answer": g[0], "tokens_in": g[1], "tokens_out": g[2], "answers": g[3]},
    }


def historical_inputs(data: RoutingData, directory: Path):
    files = {key: directory / key for key in ("folds.csv", "policies.csv")}
    if data.freeze is not None:
        hashes = data.freeze.get("historical_sha256", {})
        for name, path in files.items():
            legacy = next(
                (v for k, v in data.freeze.get("code_sha256", {}).items() if k.endswith("/step3/" + name)), None
            )
            expected = hashes.get(name, legacy)
            if expected is not None and file_sha(path) != expected:
                raise ValueError(f"historical {name} checksum mismatch")
    folds = keyed_csv(files["folds.csv"], ids=data.pids)
    assignment = np.array([int(folds[p]["fold"]) for p in data.pids])
    if set(assignment) != set(range(5)):
        raise ValueError("historical folds.csv must assign every task to one of five folds numbered 0–4")
    return assignment, keyed_csv(files["policies.csv"], "algorithm")


def estimate(
    data: RoutingData, *, historical_dir: Path | None = None, workers: int = 4, quick: bool = False, log=print
) -> dict:
    """Fit policies on one design; all fit state belongs to this run."""
    pids, R, X = data.pids, data.R, data.X
    label, library, outer, inner = data.label, data.library, data.outer, data.inner
    N, A = R.shape
    hist = historical_inputs(data, historical_dir) if historical_dir is not None else None

    def section(name):
        log("\n" + "=" * 100 + f"\n{name}\n")

    B = 10_000 if not quick else 500
    HIST_SEEDS = range(50) if not quick else range(2)
    SEEDS = range(20) if not quick else range(2)
    TUNE_SEEDS = range(5) if not quick else range(1)
    N_PERM = 20 if not quick else 2
    N_SENS = 20 if not quick else 2
    SYN_SEEDS = range(5) if not quick else range(1)
    T_START = time.perf_counter()
    cpu_start = cpu_now()
    CPU = {}

    gidx, gn, W, WN = data.bootstrap(B)
    G = len(gn)
    log(
        f"Experiment G, run {time.strftime('%Y-%m-%d %H:%M:%S %Z')}{'  (QUICK TEST RUN, NOT A RESULT)' if quick else ''}"
    )
    log(f"{N} tasks x {A} actions, {G} closure groups")

    def ci(d: np.ndarray) -> tuple[float, float, float]:
        """Mean of a per-task difference and its 95% percentile interval over resampled closure groups."""
        gd = np.bincount(gidx, d, minlength=G)
        vals = (W @ gd) / WN
        return 100 * float(d.mean()), 100 * float(np.percentile(vals, 2.5)), 100 * float(np.percentile(vals, 97.5))

    # ============================================================================================ policies
    POL: dict[str, dict] = {}  # name -> {"choice": (S, N) int, "regime": str, "labels": per-fold labels, ...}

    def record(name, regime, choices, labels=None, info=None, steps=None):
        ch = np.atleast_2d(np.asarray(choices, int))
        POL[name] = {
            "regime": regime,
            "choice": ch,
            "y": R[np.arange(N)[None, :], ch].mean(0),
            "labels": labels,
            "steps": steps,
            "info": info or {},
        }

    def per_fold_batch(fit_fns: dict, make_obs, regime: str, seeds=(None,)):
        """fit_fns: name -> fn(X, obs, inner_f) returning a scorer. make_obs(f, train, seed) -> Obs."""
        ch = {n: np.empty((len(seeds), N), int) for n in fit_fns}
        infos = {n: [] for n in fit_fns}
        labels = {n: [] for n in fit_fns}
        for si, s in enumerate(seeds):
            for f in range(5):
                train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
                obs = make_obs(f, train, s)
                for n, fn in fit_fns.items():
                    scorer, info = fn(X, obs, inner[f])
                    ch[n][si, test] = Lr.decide(scorer(X[test]))
                    infos[n].append({"fold": f, "seed": s, **info})
                    labels[n].append(obs.n)
        for n in fit_fns:
            record(n, regime, ch[n], labels=labels[n], info=infos[n], steps=labels[n])
        return infos

    # 7.3 full information
    section("Section 7.3, full information: every learner sees every training task's seven outcomes")
    c0 = cpu_now()
    fi_infos = per_fold_batch(
        {f"FI {k}": v for k, v in BATCH.items()}, lambda f, train, s: Lr.full_information(R, train), "full information"
    )
    record("no retrieval", "fixed", np.zeros(N, int))
    record("hindsight oracle (descriptive)", "oracle", np.argmax(R, 1))
    CPU["full information"] = cpu_now() - c0
    for k in ("FI supervised", "FI LinTS"):
        log(
            k,
            "chosen hyperparameters per fold:",
            [i.get("C", i.get("lam")) for i in fi_infos[k]],
            "fallbacks:",
            [i["fallbacks"] for i in fi_infos[k] if i.get("fallbacks")] or "none",
        )
    log("FI best fixed arm per fold:", [i["arm"] for i in fi_infos["FI best fixed"]])

    # calibration predictions (held-out, every task-action cell)
    cal = {"supervised": np.empty((N, A)), "LinTS mean": np.empty((N, A))}
    for f in range(5):
        train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
        obs = Lr.full_information(R, train)
        cal["supervised"][test] = Lr.fit_supervised(X, obs, inner[f])[0](X[test])
        cal["LinTS mean"][test] = Lr.fit_lints_tuned(X, obs, inner[f])[0](X[test])

    # 7.4 matched log
    section("Section 7.4, matched fixed log: one uniformly drawn action per training task, identical for every learner")
    c0 = cpu_now()
    ml_infos = per_fold_batch(
        {f"ML {k}": v for k, v in BATCH.items()},
        lambda f, train, s: Lr.uniform_log(R, train, np.random.default_rng([SEED, 2, f, s])),
        "matched log",
        seeds=list(SEEDS),
    )
    CPU["matched log"] = cpu_now() - c0
    log(
        "ML supervised C choices:",
        dict(Counter(i["C"] for i in ml_infos["ML supervised"])),
        "| ML LinTS lam choices:",
        dict(Counter(i["lam"] for i in ml_infos["ML LinTS"])),
    )
    fb = Counter(tuple(x) for i in ml_infos["ML supervised"] for x in i["fallbacks"])
    log("ML supervised constant-label fallbacks (action, reason): count over 5 folds x seeds:", dict(fb) or "none")

    # 7.5 single-pass simulator
    section("Section 7.5, single-pass simulator: learners choose their own action once per training task")
    c0 = cpu_now()

    with ProcessPoolExecutor(workers) as pool:
        tuned = {}
        res = list(
            pool.map(
                partial(tune_job, data, TUNE_SEEDS),
                [(f, lam, v) for f in range(5) for lam in Lr.LAM_GRID for v in Lr.V_GRID],
            )
        )
        for f in range(5):
            cand = [(val, lam, -v) for (ff, lam, v, val) in res if ff == f]
            best = max(c[0] for c in cand)
            top = sorted([c for c in cand if c[0] == best], key=lambda c: (c[1], c[2]), reverse=True)[0]
            tuned[f] = {"lam": top[1], "v": -top[2]}
        log(
            "SS LinTS (lam, v) per fold, by inner one-pass pass count over seeds",
            list(TUNE_SEEDS),
            ":",
            [tuned[f] for f in range(5)],
        )
        jobs = [
            (f, s, n, p)
            for s in SEEDS
            for f in range(5)
            for n, p in [("cts", {}), ("linucb", {"alpha": 1.0}), ("lints", None)]
        ]
        jobs = [(f, s, n, tuned[f] if n == "lints" else p) for f, s, n, p in jobs]
        out = list(pool.map(partial(ss_job, data), jobs))
    ss = {n: np.empty((len(SEEDS), N), int) for n in ("cts", "linucb", "lints", "lints_draw")}
    ss_uniq = {n: [] for n in ("cts", "linucb", "lints")}
    for f, s, name, test, greedy, draw, uniq, steps in out:
        si = list(SEEDS).index(s)
        ss[name][si, test] = greedy
        if draw is not None:
            ss["lints_draw"][si, test] = draw
        ss_uniq[name].append((uniq, steps))
    for key, nm in [("cts", "SS CTS"), ("linucb", "SS LinUCB"), ("lints", "SS LinTS")]:
        record(
            nm,
            "single-pass simulator",
            ss[key],
            labels=[u for u, _ in ss_uniq[key]],
            steps=[t for _, t in ss_uniq[key]],
            info={"tuned": tuned} if key == "lints" else {},
        )
    record("SS LinTS, posterior draw at held-out (diagnostic)", "single-pass simulator", ss["lints_draw"])
    CPU["single-pass simulator"] = cpu_now() - c0

    # 7.1 / 7.2 historical procedure
    section("Historical ten-epoch procedure")
    c0 = cpu_now()
    hist_check = {}
    with ProcessPoolExecutor(workers) as pool:
        hn = list(pool.map(partial(hist_job, data), [(n, s, outer) for n in ("cts", "linucb") for s in SEEDS]))
        if hist is not None:
            hist_fold, old = hist
            hr = list(
                pool.map(partial(hist_job, data), [(n, s, hist_fold) for n in ("cts", "linucb") for s in HIST_SEEDS])
            )
    CPU["historical reproduction and procedure"] = cpu_now() - c0
    if hist is not None:
        for name in ("cts", "linucb"):
            res = np.stack([r[2] for r in hr if r[0] == name])
            arms = np.stack([r[3] for r in hr if r[0] == name])
            share = np.bincount(arms.ravel(), minlength=A) / arms.size
            mine = {
                "terminal_pass": round(float(res.mean()), 4),
                **{f"pick_arm{a}": round(float(share[a]), 4) for a in range(A)},
            }
            theirs = {k: float(old[name][k]) for k in mine}
            ok = all(abs(mine[k] - theirs[k]) < 1e-9 for k in mine)
            st = [x for r in hr if r[0] == name for x in r[4]]
            hist_check[name] = {
                "reproduced": ok,
                "this_run": mine,
                "policies_csv": theirs,
                "seeds": len(list(HIST_SEEDS)),
                "mean_unique_labels_per_fold": float(np.mean([x["unique"] for x in st])),
                "mean_update_steps_per_fold": float(np.mean([x["steps"] for x in st])),
                "mean_n_train": float(np.mean([x["n_train"] for x in st])),
                "mean_cts_pseudo_counts": float(np.mean([x["pseudo_counts"] for x in st])) if name == "cts" else None,
            }
            log(
                f"{name:7} historical folds, {len(list(HIST_SEEDS))} seeds: held-out {mine['terminal_pass']:.4f} "
                f"(policies.csv {theirs['terminal_pass']:.4f}); action shares {'match' if ok else 'DIFFER'}; "
                f"REPRODUCED: {ok}"
            )
            log(
                f"        per training fold: {hist_check[name]['mean_n_train']:.0f} tasks, "
                f"{hist_check[name]['mean_update_steps_per_fold']:.0f} update steps, "
                f"{hist_check[name]['mean_unique_labels_per_fold']:.0f} distinct labels "
                f"({hist_check[name]['mean_update_steps_per_fold'] / hist_check[name]['mean_unique_labels_per_fold']:.1f} "
                f"steps per distinct label)"
                + (
                    f"; CTS Beta pseudo-counts {hist_check[name]['mean_cts_pseudo_counts']:.0f}"
                    if name == "cts"
                    else ""
                )
            )
    for name, nm in [("cts", "HP CTS (ten epochs)"), ("linucb", "HP LinUCB (ten epochs)")]:
        rows = [r for r in hn if r[0] == name]
        record(
            nm,
            "historical procedure, new folds",
            np.stack([r[3] for r in rows]),
            labels=[x["unique"] for r in rows for x in r[4]],
            steps=[x["steps"] for r in rows for x in r[4]],
            info={"pseudo_counts": [x["pseudo_counts"] for r in rows for x in r[4]]},
        )

    # ============================================================================================ comparisons
    section(f"Section 8, primary contrast and the full comparison table (held-out, new outer folds, {N:,} tasks)")
    ref, base0 = POL["FI best fixed"]["y"], POL["no retrieval"]["y"]
    prim = POL["FI supervised"]["y"] - ref
    pm, plo, phi = ci(prim)
    per_fold = [100 * float(prim[outer == f].mean()) for f in range(5)]
    fx, br = int((prim > 0).sum()), int((prim < 0).sum())
    log(
        f"PRIMARY  supervised (full information) {100 * POL['FI supervised']['y'].mean():.2f}%  minus  best fixed "
        f"(full labels) {100 * ref.mean():.2f}%  =  {pm:+.2f} points, 95% interval [{plo:+.2f}, {phi:+.2f}]"
    )
    log(
        f"         fixes {fx}, breaks {br}; per outer fold {[round(x, 2) for x in per_fold]}; "
        f"training labels per fold {POL['FI supervised']['labels'][:5]}"
    )
    gate = (
        "worth a frozen routing test on fresh data"
        if pm >= 1 and plo > 0
        else "stop this formulation (upper limit below 1 point)"
        if phi < 1
        else "inconclusive"
    )
    log(f"         development gate (section 8): {gate}")

    rows = []
    order = [
        "no retrieval",
        "FI best fixed",
        "FI per-library best",
        "FI supervised",
        "FI LinUCB",
        "FI LinTS",
        "FI CTS",
        "ML best fixed",
        "ML per-library best",
        "ML supervised",
        "ML LinUCB",
        "ML LinTS",
        "ML CTS",
        "SS CTS",
        "SS LinUCB",
        "SS LinTS",
        "SS LinTS, posterior draw at held-out (diagnostic)",
        "HP CTS (ten epochs)",
        "HP LinUCB (ten epochs)",
        "hindsight oracle (descriptive)",
    ]
    log(
        f"\n{'policy':52} {'regime':32} {'pass %':>7} {'vs best fixed (FI), points':>34} {'vs no retrieval':>28} "
        f"{'fix':>6} {'break':>6}  labels/fold  shares of actions 0-6"
    )
    for nm in order:
        p = POL[nm]
        d1, d0 = p["y"] - ref, p["y"] - base0
        m1, m0 = ci(d1), ci(d0)
        share = np.bincount(p["choice"].ravel(), minlength=A) / p["choice"].size
        lab = p["labels"]
        labs = f"{np.mean(lab):.0f}" if lab else ("-" if nm != "no retrieval" else "0")
        log(
            f"{nm:52} {p['regime']:32} {100 * p['y'].mean():7.2f} {m1[0]:+8.2f} [{m1[1]:+6.2f}, {m1[2]:+6.2f}]"
            f"          {m0[0]:+7.2f} [{m0[1]:+6.2f}, {m0[2]:+6.2f}] {np.clip(d1, 0, None).sum():6.1f} "
            f"{np.clip(-d1, 0, None).sum():6.1f}  {labs:>10}  " + " ".join(f"{v:.2f}" for v in share)
        )
        rows.append(
            {
                "policy": nm,
                "regime": p["regime"],
                "pass": float(p["y"].mean()),
                "seeds": int(p["choice"].shape[0]),
                "vs_best_fixed_pp": m1,
                "vs_no_retrieval_pp": m0,
                "fixes_vs_best_fixed": float(np.clip(d1, 0, None).sum()),
                "breaks_vs_best_fixed": float(np.clip(-d1, 0, None).sum()),
                "per_fold_vs_best_fixed_pp": [100 * float(d1[outer == f].mean()) for f in range(5)],
                "mean_labels_per_fold": float(np.mean(lab)) if lab else None,
                "mean_update_steps_per_fold": float(np.mean(p["steps"])) if p["steps"] else None,
                "action_shares": share.tolist(),
            }
        )

    log("\nPaired gaps between regimes for the same learner family (secondary diagnostics):")
    fam = []
    for a_, b_ in [
        ("FI LinUCB", "ML LinUCB"),
        ("FI LinUCB", "SS LinUCB"),
        ("FI LinUCB", "HP LinUCB (ten epochs)"),
        ("FI LinTS", "ML LinTS"),
        ("FI LinTS", "SS LinTS"),
        ("FI CTS", "ML CTS"),
        ("FI CTS", "SS CTS"),
        ("FI CTS", "HP CTS (ten epochs)"),
        ("FI supervised", "ML supervised"),
        ("ML supervised", "ML LinUCB"),
        ("ML supervised", "ML LinTS"),
        ("FI supervised", "FI LinTS"),
        ("FI supervised", "FI LinUCB"),
        ("FI supervised", "FI per-library best"),
        ("SS LinTS", "SS LinUCB"),
        ("HP CTS (ten epochs)", "SS CTS"),
        ("HP LinUCB (ten epochs)", "SS LinUCB"),
    ]:
        mm = ci(POL[a_]["y"] - POL[b_]["y"])
        fam.append({"a": a_, "b": b_, "diff_pp": mm})
        log(f"   {a_:28} minus {b_:28} {mm[0]:+6.2f} [{mm[1]:+6.2f}, {mm[2]:+6.2f}]")

    # decision rules (section 8)
    fam_d = {(x["a"], x["b"]): x["diff_pp"] for x in fam}
    learn = [
        (a_, b_)
        for (a_, b_), (mm, lo, hi) in fam_d.items()
        if a_.startswith("FI ")
        and not b_.startswith("FI ")
        and not b_.startswith("ML ")
        and mm >= 1
        and lo > 0
        and POL[a_]["y"].mean() >= ref.mean()
    ]
    any_lb = [r["policy"] for r in rows if r["vs_best_fixed_pp"][1] > 0 and "oracle" not in r["policy"]]
    rules = {
        "investigate learning": learn,
        "improve the actions": pm < 1,
        "stop this formulation": bool(phi < 1 and not any_lb),
        "policies with lower limit above 0 vs best fixed": any_lb,
    }
    log("\nSection 8 interpretation rules:", json.dumps(rules))

    # ============================================================================================ checks
    section("Section 9, checks: synthetic signal, group-respecting permutation, calibration, fold sensitivity")
    c0 = cpu_now()

    syn = {"known signal": [], "no signal": []}
    clus = Lr.cluster_of(X)
    for s in SYN_SEEDS:
        rs = np.random.default_rng([SEED, 6, s])
        P = np.full((N, A), 0.4)
        mn = np.isin(clus, [0, 4])  # numpy, matplotlib clusters
        P[:, 2], P[:, 5] = np.where(mn, 0.7, 0.2), np.where(mn, 0.2, 0.7)
        Rk = (rs.random((N, A)) < P).astype(int)
        Rn = (rs.random((N, A)) < 0.44).astype(int)
        for key, Ru in (("known signal", Rk), ("no signal", Rn)):
            syn[key].append(fi_contrast(X, Ru, outer, inner, ("supervised", "LinUCB", "LinTS"), log_seeds=range(5)))
    for key, vals in syn.items():
        log(
            f"synthetic {key:12} gain over best fixed, points, mean over {len(vals)} seeds: "
            + ", ".join(f"{k} {np.mean([v[k] for v in vals]):+.2f}" for k in vals[0])
        )

    perm = []
    sizes = {}
    for g in range(G):
        sizes.setdefault(int(gn[g]), []).append(g)
    members = [np.flatnonzero(gidx == g) for g in range(G)]
    for k in range(N_PERM):
        rp = np.random.default_rng([SEED, 4, k])
        Xp = X.copy()
        for sz, gs in sizes.items():
            donors = [gs[j] for j in rp.permutation(len(gs))]
            for g, h in zip(gs, donors):
                Xp[members[g]] = X[members[h]]
        perm.append(fi_contrast(Xp, R, outer, inner)["FI supervised"])
    log(
        f"permutation (feature blocks swapped among same-size groups, {N_PERM} draws): primary contrast mean "
        f"{np.mean(perm):+.2f}, range [{min(perm):+.2f}, {max(perm):+.2f}]; observed {pm:+.2f}; "
        f"share of draws at or above observed {np.mean(np.array(perm) >= pm - 1e-12):.2f}"
    )

    cal_rows = []
    for k, P_ in cal.items():
        brier = ((P_ - R) ** 2).mean(0)
        outside = float(((P_ < 0) | (P_ > 1)).mean())
        Pc = np.clip(P_, 0, 1)
        bins = np.minimum((Pc * 10).astype(int), 9)
        rel = [
            (
                b / 10,
                int((bins == b).sum()),
                float(Pc[bins == b].mean()) if (bins == b).any() else None,
                float(R[bins == b].mean()) if (bins == b).any() else None,
            )
            for b in range(10)
        ]
        cal_rows.append(
            {
                "model": k,
                "brier_per_action": brier.tolist(),
                "brier": float(brier.mean()),
                "share_outside_0_1": outside,
                "reliability": rel,
            }
        )
        log(
            f"calibration {k:11} Brier per action "
            + " ".join(f"{x:.3f}" for x in brier)
            + f" | mean {brier.mean():.4f}; predictions outside [0, 1]: {outside:.1%}"
        )
        log(
            "            reliability (bin, n, mean predicted, observed): "
            + "; ".join(f"{b:.1f} {n} {mp:.2f} {ob:.2f}" for b, n, mp, ob in rel if n)
        )
    log(
        f"            constant predictor (each action's overall rate) Brier: {(R.mean(0) * (1 - R.mean(0))).mean():.4f}"
    )

    sens = []
    for s in range(1, N_SENS + 1):
        o_s, i_s = make_folds(label, library, pids, seed=s)
        sens.append(fi_contrast(X, R, o_s, i_s)["FI supervised"])
    log(
        f"fold sensitivity ({N_SENS} other outer-fold draws): primary contrast mean {np.mean(sens):+.2f}, "
        f"range [{min(sens):+.2f}, {max(sens):+.2f}] (descriptive; the primary stays the frozen folds)"
    )
    CPU["checks"] = cpu_now() - c0

    # ============================================================================================ costs
    section("Section 10, costs")
    obs_all = Lr.full_information(R, np.arange(N))
    sfit = Lr.fit_supervised_C(X, obs_all, 1.0)
    lu = bandits.make("linucb", alpha=1.0)
    lt = Lr.make("lints", lam=1.0, v=0.5)
    lt.fit_batch(X, np.zeros(N, int), R[:, 0])
    ct = bandits.make("cts")
    x1 = X[0]
    xs = X[:1]
    lt_direct = Lr.make("lints", lam=1.0, v=0.5)

    def lints_direct_update():
        lt_direct.B[0] += np.outer(x1, x1)
        lt_direct.Binv[0] = np.linalg.inv(lt_direct.B[0])

    micro = {
        "supervised_predict_us": bench(lambda: sfit.proba(xs)),
        "linucb_select_us": bench(lambda: lu.select(x1)),
        "lints_select_us": bench(lambda: lt.select(x1)),
        "lints_update_sherman_morrison_us": bench(lambda: lt.update(x1, 1, 1.0)),
        "lints_update_direct_inverse_us": bench(lints_direct_update),
        "cts_select_us": bench(lambda: ct.select(x1)),
    }
    CPU["total_this_process_and_children_s"] = cpu_now() - cpu_start
    costs = {
        "router_microbenchmarks_median": micro,
        "cpu_seconds_by_section": CPU,
        "wall_seconds": time.perf_counter() - T_START,
        "new_model_calls": 0,
    }
    if data.db is not None:
        stored = database_costs(data.db)
        micro["features_per_question_ms"] = stored.pop("features_per_question_ms")
        costs.update(stored)
    else:
        costs["stored_metrics_status"] = "UNAVAILABLE"
    summary = {
        "primary": {
            "supervised_fi": float(POL["FI supervised"]["y"].mean()),
            "best_fixed_fi": float(ref.mean()),
            "diff_pp": pm,
            "ci_pp": [plo, phi],
            "fixes": fx,
            "breaks": br,
            "per_fold_pp": per_fold,
            "gate": gate,
        },
        "table": rows,
        "regime_gaps": fam,
        "rules": rules,
        "synthetic": syn,
        "permutation_primary_pp": perm,
        "fold_sensitivity_primary_pp": sens,
        "calibration": cal_rows,
        "ss_lints_tuning": {str(k): v for k, v in tuned.items()},
        "fi_infos": {k: v for k, v in fi_infos.items()},
        "seeds": {
            "bootstrap": SEED,
            "resamples": B,
            "log_seeds": list(SEEDS),
            "sim_seeds": list(SEEDS),
            "hist_seeds": len(HIST_SEEDS) if hist is not None else 0,
        },
    }
    return {"summary": summary, "historical_check": hist_check, "policies": POL, "order": order, "costs": costs}


def write_results(data: RoutingData, result: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for key in ("summary", "historical_check", "costs"):
        (out / f"{key}.json").write_text(json.dumps(result[key], indent=1, default=float) + "\n")
    POL, order = result["policies"], result["order"]
    R, pids, label, outer = data.R, data.pids, data.label, data.outer
    A = R.shape[1]
    with open(out / "labels.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "policy",
                "regime",
                "mean_distinct_labels_per_fold",
                "mean_update_steps_per_fold",
                "repeated_steps",
                "cts_pseudo_counts",
            ]
        )
        for nm in order:
            p = POL[nm]
            if not p["labels"]:
                continue
            lab, st = float(np.mean(p["labels"])), float(np.mean(p["steps"]))
            pcs = (
                [x for x in (p["info"].get("pseudo_counts") or []) if x is not None]
                if isinstance(p["info"], dict)
                else []
            )
            w.writerow(
                [
                    nm,
                    p["regime"],
                    round(lab, 1),
                    round(st, 1),
                    round(st - lab, 1),
                    round(float(np.mean(pcs)), 1) if pcs else "",
                ]
            )
    with open(out / "per_task.csv", "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(
            ["problem_id", "closure_group", "outer_fold"]
            + [f"R{a}" for a in range(A)]
            + [f"{nm} | action" for nm in order]
            + [f"{nm} | held-out pass" for nm in order]
        )
        for i, p in enumerate(pids):
            acts = []
            for nm in order:
                c = Counter(POL[nm]["choice"][:, i].tolist())
                acts.append(
                    str(next(iter(c)))
                    if len(c) == 1 and POL[nm]["choice"].shape[0] == 1
                    else ";".join(f"{a}:{n}" for a, n in sorted(c.items()))
                )
            w.writerow(
                [p, label[p], int(outer[i])] + R[i].tolist() + acts + [round(float(POL[nm]["y"][i]), 4) for nm in order]
            )


def main(argv=None):
    args, data = arguments(extension=False, argv=argv)
    result = estimate(data, workers=args.workers, quick=args.quick, historical_dir=args.historical_dir)
    write_results(data, result, args.out)


if __name__ == "__main__":
    main()
