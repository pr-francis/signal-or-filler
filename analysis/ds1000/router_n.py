"""Fit one embedding router per model using the whole-document group folds."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.ds1000 import n_core as core  # noqa: E402
from analysis.ds1000 import n_stats as st  # noqa: E402

EMB = core.WORK / "question_embeddings.npz"
G_FOLDS = paths.WHOLE_DOCUMENT / "folds.csv"
OUT = core.OUT / "analysis"


def cmd_embed(_args) -> None:
    from analysis.ds1000.prep_n import questions
    from analysis.whole_document.part_e import Encoder
    qs = questions()
    enc = Encoder()
    vectors = np.stack([enc.encode_query(q["prompt"]) for q in qs]).astype(np.float32)
    ids = np.array([q["problem_id"] for q in qs])
    EMB.parent.mkdir(parents=True, exist_ok=True)
    np.savez(EMB, ids=ids, vectors=vectors)
    record = {"encoder": enc.identity, "questions": len(qs), "dim": int(vectors.shape[1]),
              "vectors_sha256": core.sha_text(vectors.tobytes().hex()), "ids_sha256": core.sha_text("\n".join(ids))}
    path = core.OUT / "freeze" / "question_embeddings.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, sort_keys=True) + "\n")
    print(json.dumps({k: record[k] for k in ("questions", "dim", "vectors_sha256")}))


def g_folds(pids: list[str]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    with open(G_FOLDS) as fh:
        rows = {r["problem_id"]: r for r in csv.DictReader(fh)}
    outer = np.array([int(rows[p]["outer_fold"]) for p in pids])
    inner = np.array([[int(rows[p][f"inner_in_outer{f}"]) for p in pids] for f in range(5)])
    groups = np.array([rows[p]["closure_group"] for p in pids], dtype=object)
    return outer, inner, groups


def route(X: np.ndarray, R: np.ndarray, outer: np.ndarray, inner: np.ndarray) -> dict:
    """Held-out outcome of the router and of the training folds' best fixed arm, problem by problem."""
    from adaptcode.routing import learners as Lr
    n, A = R.shape
    router, fixed = np.empty(n), np.empty(n)
    chosen, info = np.empty(n, dtype=int), []
    for f in range(5):
        train, test = np.flatnonzero(outer != f), np.flatnonzero(outer == f)
        obs = Lr.full_information(R, train)
        scorer, details, _fit = Lr.fit_supervised(X, obs, inner[f])
        pick = Lr.decide(scorer(X[test])[:, :A])           # only the model's own gate arms can be chosen
        router[test] = R[test, pick]
        chosen[test] = pick
        best = int(np.argmax(R[train].sum(0)))
        fixed[test] = R[test, best]
        info.append({"fold": f, "C": details["C"], "best_fixed": best,
                     "fallbacks": [list(x) for x in details["fallbacks"] if x[0] < A]})
    return {"router": router, "fixed": fixed, "chosen": chosen, "folds": info}


def cmd_route(args) -> None:
    from analysis.ds1000 import analyse_n
    data = np.load(EMB)
    emb = {p: v for p, v in zip(data["ids"].tolist(), data["vectors"])}
    pids, lib, _keys = analyse_n.problems(core.WORK / args.model / "adaptcode.db")
    m = analyse_n.model_matrix(args.model)
    arms = ["A0"] + [f"R{a}" for a in analyse_n.PAIRS[args.model]]
    kp = [p for p in pids if all(p in m["cells"].get(c, {}) for c in arms)]
    R = np.column_stack([analyse_n.column(m["cells"], c, kp) for c in arms])
    X = np.column_stack([np.ones(len(kp)), np.stack([emb[p] for p in kp])])
    outer, inner, groups = g_folds(kp)
    inner = np.where(inner >= 0, inner, -1)
    res = route(X, R, outer, inner)
    value = {"model": args.model, "arms": arms, "problems": len(kp),
             "router_pass": float(res["router"].mean()), "best_fixed_pass": float(res["fixed"].mean()),
             "router_minus_best_fixed": st.paired_values(res["router"], res["fixed"], groups),
             "arms_chosen": {arms[a]: int((res["chosen"] == a).sum()) for a in range(len(arms))},
             "folds": res["folds"]}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.model}_router.json").write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")
    print(json.dumps({k: value[k] for k in ("model", "router_pass", "best_fixed_pass", "arms_chosen")}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("embed")
    r = sub.add_parser("route")
    r.add_argument("model", choices=("qwen-7b", "qwen-1.5b", "qwen-14b"))
    args = ap.parse_args()
    {"embed": cmd_embed, "route": cmd_route}[args.step](args)


if __name__ == "__main__":
    main()
