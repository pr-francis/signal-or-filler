"""Compare zero-shot routing and concatenation on whole documents and passages."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.ds1000 import n_stats as st  # noqa: E402
from analysis.mixed_workload import freeze_w as fw  # noqa: E402

RES = paths.CONTROLS / "part_a"
FULL_MODEL = "qwen2.5-coder-7b-instruct-awq@selfhost-vllm-colab-t4"
SOURCE_ARM = {"docs": (2, 1), "stackoverflow": (4, 3), "github": (6, 5)}     # (k = 5 arm, k = 1 arm)
ROUTES = RES / "routes.jsonl"


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")


# routes
def cmd_routes(_args) -> None:
    merged = fw.WORK / "routing_answers.jsonl"
    text = {}
    for line in merged.read_text(encoding="utf-8").split("\n"):
        if line:
            d = json.loads(line)
            text[d["prompt_hash"]] = d["raw_response"]
    rows = []
    for line in (fw.OUT / "routing_conditions.jsonl").read_text().split("\n"):
        if not line:
            continue
        r = json.loads(line)
        choice, fell_back = fw.parse_route(text[r["prompt_hash"]], allow_none=r["router"] == "ZN")
        rows.append({"problem_id": r["problem_id"], "router": r["router"], "choice": choice, "fallback": fell_back})
    RES.mkdir(parents=True, exist_ok=True)
    ROUTES.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    counts = {}
    for r in rows:
        c = counts.setdefault(r["router"], {})
        c[r["choice"]] = c.get(r["choice"], 0) + 1
        c["fallback"] = c.get("fallback", 0) + r["fallback"]
    print(json.dumps(counts, indent=1))


# matrices
def problems() -> tuple[list[str], np.ndarray, list[str]]:
    from analysis.ds1000.analyse_n import problems as n_problems
    return n_problems(paths.ARTIFACTS / "ds1000" / "qwen-7b" / "adaptcode.db")


def executed(db: Path, model_id: str, arms: list[int], pids: list[str]) -> np.ndarray:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    dh = con.execute("SELECT value FROM config WHERE key='frozen_decode_hash'").fetchone()[0]
    got = {(p, a): int(v) for p, a, v in con.execute(
        "SELECT problem_id, arm_id, passed FROM executions WHERE model_id=? AND decode_hash=? AND sample_idx=0",
        (model_id, dh))}
    con.close()
    return np.array([[got.get((p, a), np.nan) for a in arms] for p in pids], dtype=float)


def prompt_tokens(db: Path, arms: list[int], pids: list[str], model_id: str) -> np.ndarray:
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    tok = {(p, a): t for p, a, t in con.execute(
        "SELECT c.problem_id, c.arm_id, q.prompt_tokens FROM conditions c JOIN prompts q USING(prompt_hash) "
        "WHERE c.model_id = ?", (model_id,))}
    con.close()
    return np.array([[tok.get((p, a), np.nan) for a in arms] for p in pids], dtype=float)


def cross_fitted_fixed(R: np.ndarray, d: st.Design) -> tuple[np.ndarray, list[int]]:
    """Per problem, the outcome of the arm with the most passes on the other folds' groups (gate protocol 5.3,
    unit group weights)."""
    out, chosen = np.empty(len(R)), []
    for f in range(st.K_FOLDS):
        tr, te = d.fold != f, d.fold == f
        a = int(np.argmax(R[tr].sum(0)))
        out[te] = R[te, a]
        chosen.append(a)
    return out, chosen


def policies(R: np.ndarray, ca: np.ndarray, routes: dict[str, list[str]], d: st.Design) -> dict[str, np.ndarray]:
    """Per-problem outcome of every policy on one matrix (columns: arm 0 to 6)."""
    fixed, _ = cross_fitted_fixed(R, d)
    best_in = int(np.argmax(R.mean(0)))

    def routed(router: str, k: int) -> np.ndarray:
        col = []
        for i, c in enumerate(routes[router]):
            col.append(R[i, 0] if c == "none" else R[i, SOURCE_ARM[c][0 if k == 5 else 1]])
        return np.array(col, dtype=float)

    return {"No-RAG": R[:, 0], "Static-Best (in-sample)": R[:, best_in], "Static-Best (cross-fitted)": fixed,
            "Random (expected)": R.mean(1), "Concatenate-All": ca, "Zero-shot router": routed("ZR", 5),
            "Zero-shot router, k = 1 (secondary)": routed("ZR", 1),
            "Zero-shot router with none (labelled extra)": routed("ZN", 5), "Oracle (hindsight)": R.max(1)}


def cmd_analyse(_args) -> None:
    pids, lib, keys = problems()
    st.Design(lib, keys)
    groups = np.array(keys, dtype=object)
    routes = {"ZR": [], "ZN": []}
    by = {(r["problem_id"], r["router"]): r["choice"] for r in map(json.loads, ROUTES.read_text().split("\n")[:-1])}
    for router in routes:
        routes[router] = [by[(p, router)] for p in pids]
    full_db = paths.ARTIFACTS / "full" / "adaptcode.db"
    n_db = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "adaptcode.db"
    w_db = fw.WORK / "adaptcode.db"
    stored = executed(full_db, FULL_MODEL, list(range(7)), pids)
    n_mat = executed(n_db, FULL_MODEL, list(range(7)), pids)
    ca = executed(w_db, FULL_MODEL, [fw.CA_STORED, fw.CA_V2], pids)
    missing = {"stored": int(np.isnan(stored).sum()), "N": int(np.isnan(n_mat).sum()), "W": int(np.isnan(ca).sum())}
    ok = ~(np.isnan(stored).any(1) | np.isnan(n_mat).any(1) | np.isnan(ca).any(1))
    if ok.mean() < 0.98:
        raise SystemExit(f"only {ok.sum()} complete problems; below 98% coverage")
    sub = st.Design(lib[ok], [k for k, o in zip(keys, ok) if o])
    g = groups[ok]
    r_ok = {r: [c for c, o in zip(routes[r], ok) if o] for r in routes}
    out = {"problems": int(ok.sum()), "missing_cells": missing, "matrices": {}}
    primary = {}
    for name, R, col in (("stored", stored[ok], ca[ok, 0]), ("N", n_mat[ok], ca[ok, 1])):
        pol = policies(R, col, r_ok, sub)
        fixed = pol["Static-Best (cross-fitted)"]
        m = {"pass": {k: float(v.mean()) for k, v in pol.items()},
             "cross_fitted_fixed_arms": cross_fitted_fixed(R, sub)[1],
             "against_cross_fitted_fixed": {k: st.paired_values(v, fixed, g) for k, v in pol.items()
                                            if k not in ("Static-Best (cross-fitted)", "Oracle (hindsight)",
                                                         "Random (expected)")},
             "against_no_rag": {k: st.paired_values(pol[k], pol["No-RAG"], g) for k in
                                ("Concatenate-All", "Zero-shot router", "Zero-shot router with none (labelled extra)")}}
        primary[f"{name}: Concatenate-All"] = m["against_cross_fitted_fixed"]["Concatenate-All"]
        primary[f"{name}: Zero-shot router"] = m["against_cross_fitted_fixed"]["Zero-shot router"]
        out["matrices"][name] = m
    holm = st.holm([v["p_signflip"] for v in primary.values()])
    out["primary"] = {k: dict(v, holm=h) for (k, v), h in zip(primary.items(), holm)}
    # routing counts and tokens
    out["routes"] = {r: {c: routes[r].count(c) for c in sorted(set(routes[r]))} for r in routes}
    tok_stored = prompt_tokens(full_db, list(range(7)), pids, FULL_MODEL)
    tok_n = prompt_tokens(n_db, list(range(7)), pids, FULL_MODEL)
    tok_ca = prompt_tokens(w_db, [fw.CA_STORED, fw.CA_V2], pids, FULL_MODEL)
    route_tok = {}
    for line in (fw.WORK / "routing_prompts.jsonl").read_text(encoding="utf-8").split("\n"):
        if line:
            r = json.loads(line)
            route_tok[(r["problem_id"], r["router"])] = r["prompt_tokens"]
    rmap = [json.loads(x) for x in (fw.OUT / "routing_conditions.jsonl").read_text().split("\n") if x]
    by_hash = {}
    for r in rmap:
        by_hash.setdefault((r["router"], r["prompt_hash"]), []).append(r["problem_id"])
    per_problem_route = {}
    for (router, _h), ps in by_hash.items():
        t = next((route_tok[(p, router)] for p in ps if (p, router) in route_tok), np.nan)
        for p in ps:
            per_problem_route[(p, router)] = t
    tokens = {}
    for name, T, cat in (("stored", tok_stored, tok_ca[:, 0]), ("N", tok_n, tok_ca[:, 1])):
        def routed_tokens(router):
            vals = []
            for i, p in enumerate(pids):
                c = routes[router][i]
                arm = 0 if c == "none" else SOURCE_ARM[c][0]
                vals.append(per_problem_route[(p, router)] + T[i, arm])
            return float(np.nanmean(vals))
        tokens[name] = {"arms": [float(np.nanmean(T[:, a])) for a in range(7)], "Concatenate-All": float(np.nanmean(cat)),
                        "Zero-shot router (routing call plus answer)": routed_tokens("ZR"),
                        "Zero-shot router with none (routing call plus answer)": routed_tokens("ZN")}
    out["mean_prompt_tokens"] = tokens
    out["stored_bandits_step3"] = json.loads(sqlite3.connect(f"file:{full_db}?mode=ro", uri=True).execute(
        "SELECT value FROM replay_summary WHERE key='summary'").fetchone()[0])["algorithms"]
    router_n = paths.DS1000 / "analysis" / "qwen-7b_router.json"
    if router_n.exists():
        r = json.loads(router_n.read_text())
        out["supervised_router_N"] = {"router_pass": r["router_pass"], "best_fixed_pass": r["best_fixed_pass"],
                                      "difference": r["router_minus_best_fixed"]}
    write_json(RES / "results.json", out)
    print(json.dumps({"problems": out["problems"], "primary": {k: {x: v[x] for x in ("diff_pp", "ci_pp", "p_signflip", "holm")}
                                                              for k, v in out["primary"].items()},
                      "pass": {k: out["matrices"][k]["pass"] for k in out["matrices"]}}, indent=1, default=float))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("routes")
    sub.add_parser("analyse")
    args = ap.parse_args()
    {"routes": cmd_routes, "analyse": cmd_analyse}[args.step](args)


if __name__ == "__main__":
    main()
