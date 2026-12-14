"""Estimate passage effects, coverage and library selection on complete DS-1000 matrices."""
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

from analysis.ds1000 import n_core as core  # noqa: E402
from analysis.ds1000 import n_stats as st  # noqa: E402

FREEZE = core.OUT / "freeze"
OUT = core.OUT / "analysis"
FULL_DB = paths.ARTIFACTS / "full" / "adaptcode.db"
CLOSURE = paths.WHOLE_DOCUMENT / "groups.csv"
MODELS = ("qwen-7b", "qwen-1.5b", "qwen-14b")
PAIRS = {"qwen-7b": [1, 2, 3, 4, 5, 6], "qwen-1.5b": [1, 2, 3, 4, 5, 6], "qwen-14b": [2, 4, 6]}
K5 = [2, 4, 6]
C5_MIN = 0.98


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")


def problems(db: Path) -> tuple[list[str], np.ndarray, list[str]]:
    """Problem ids in the gate's order (library, then DS-1000 id), their library and origin group."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    rows = con.execute("SELECT problem_id, library, perturbation_origin_id FROM problems "
                       "ORDER BY library, ds1000_id").fetchall()
    con.close()
    pids = [r[0] for r in rows]
    return pids, np.array([r[1] for r in rows], dtype=object), st.origin_groups(pids, [r[2] for r in rows])


def closure_groups(pids: list[str]) -> np.ndarray:
    import csv
    with open(CLOSURE) as fh:
        table = {r["problem_id"]: r["closure_group"] for r in csv.DictReader(fh)}
    return np.array([table[p] for p in pids], dtype=object)


# reproduce
def cmd_reproduce(_args) -> None:
    """Compare the library rule with the fixed arm on the original seven arms."""
    from adaptcode.matrix import load_matrix
    con = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    m = load_matrix(con)
    origin = {r["problem_id"]: r["perturbation_origin_id"] for r in con.execute(
        "SELECT problem_id, perturbation_origin_id FROM problems")}
    con.close()
    pids = m["problem_ids"]
    design = st.Design(m["lib"], st.origin_groups(pids, [origin[p] for p in pids]))
    result = st.gate(m["R"], design, [f"arm{a}" for a in range(7)])
    print(json.dumps(result, indent=2))


def model_matrix(model: str) -> dict:
    """{condition: {problem_id: 0/1}} from the model's executions; infrastructure failures are missing."""
    cfg_db = core.WORK / model / "adaptcode.db"
    cmap = [json.loads(line) for line in (FREEZE / model / "conditions.jsonl").read_text().splitlines()]
    con = sqlite3.connect(f"file:{cfg_db}?mode=ro", uri=True)
    model_id = con.execute("SELECT value FROM config WHERE key='frozen_model_id'").fetchone()[0]
    dh = con.execute("SELECT value FROM config WHERE key='frozen_decode_hash'").fetchone()[0]
    passed = {(p, a): int(v) for p, a, v in con.execute(
        "SELECT problem_id, arm_id, passed FROM executions WHERE model_id=? AND decode_hash=? AND sample_idx=0",
        (model_id, dh))}
    con.close()
    out: dict[str, dict[str, int]] = {}
    for r in cmap:
        v = passed.get((r["problem_id"], r["arm_id"]))
        if v is not None:
            out.setdefault(r["condition"], {})[r["problem_id"]] = v
    return {"cells": out, "conditions": sorted({r["condition"] for r in cmap}),
            "expected": {c: sorted({r["problem_id"] for r in cmap if r["condition"] == c})
                         for c in {r["condition"] for r in cmap}}}


def column(cells: dict, condition: str, pids: list[str]) -> np.ndarray:
    values = cells.get(condition, {})
    return np.array([values.get(p, np.nan) for p in pids], dtype=float)


def exact_mask(pids: list[str], pairs: list[int]) -> np.ndarray:
    """True where the placebo of that arm has exactly the real unit lengths (empty arms count as exact)."""
    public = {r["problem_id"]: r for r in map(json.loads, (core.OUT / "placebo.jsonl").read_text().splitlines())}
    return np.array([[bool(public[p]["arms"][str(a)]["same_lengths"]) for a in pairs] for p in pids])


# analyse
def cmd_analyse(args) -> None:
    model = args.model
    pids, lib, group_keys = problems(core.WORK / model / "adaptcode.db")
    m = model_matrix(model)
    cells = m["cells"]
    main_conditions = [c for c in m["conditions"] if c not in ("GD", "GP")]
    expected = sum(len(m["expected"][c]) for c in main_conditions)
    present = sum(len(cells.get(c, {})) for c in main_conditions)
    c5 = present / expected
    if c5 < C5_MIN:
        raise SystemExit(f"{model}: {present} of {expected} cells ({100 * c5:.1f} %), below gate check C5")
    complete = [p for p in pids if all(p in cells.get(c, {}) for c in main_conditions)]
    keep = np.array([p in set(complete) for p in pids])
    kp = [p for p, k in zip(pids, keep) if k]
    design = st.Design(lib[keep], [g for g, k in zip(group_keys, keep) if k])
    groups = np.array([g for g, k in zip(group_keys, keep) if k], dtype=object)
    pairs = PAIRS[model]
    gate_arms = ["A0"] + [f"R{a}" for a in pairs]
    R = np.column_stack([column(cells, c, kp) for c in gate_arms])
    real = np.column_stack([column(cells, f"R{a}", kp) for a in pairs])
    plac = np.column_stack([column(cells, f"P{a}", kp) for a in pairs])
    a0 = column(cells, "A0", kp)
    k5 = [pairs.index(a) for a in K5]
    detected_scipy = _no_docs(pids)       # the 112 questions detected as SciPy (no documentation passages)
    result = {
        "model": model, "problems": len(pids), "complete_problems": len(kp),
        "checks": {"C5_cells_present": present, "C5_cells_expected": expected, "C5_share": c5,
                   "C4_docs_arms_empty_share": float(np.mean([p in detected_scipy for p in pids])),
                   "C4_note": "declared deviation: 112 of 1,000 questions detected as SciPy have no documentation"},
        "gate": dict(st.gate(R, design, gate_arms), variant=("seven arms" if len(gate_arms) == 7 else
                                                             "four arms (A0 and the k = 5 arms), labelled as such")),
        "content": st.content(real, plac, groups),
        "content_k5": st.content(real[:, k5], plac[:, k5], groups),
        "room": st.room(a0, real, plac, groups),
        # N5: the three sizes compared on the conditions they share (A0 and the k = 5 arms and placebos)
        "gate_k5": dict(st.gate(np.column_stack([a0] + [real[:, i] for i in k5]), design, ["A0", "R2", "R4", "R6"]),
                        variant="four arms (A0 and the k = 5 arms), for the comparison of sizes"),
        "room_k5": st.room(a0, real[:, k5], plac[:, k5], groups),
        "per_pair": {f"R{a}-P{a}": st.paired_values(real[:, i], plac[:, i], groups) for i, a in enumerate(pairs)},
        "per_arm_vs_A0": {f"R{a}": st.paired_values(real[:, i], a0, groups) for i, a in enumerate(pairs)},
        "placebo_vs_A0": {f"P{a}": st.paired_values(plac[:, i], a0, groups) for i, a in enumerate(pairs)},
    }
    result["per_pair_holm"] = dict(zip(result["per_pair"], st.holm([v["p_signflip"] for v in result["per_pair"].values()])))
    # sensitivity analyses
    mask = exact_mask(kp, pairs)
    result["sensitivity"] = {
        "content_exact_placebos_only": st.content(real, plac, groups, mask=mask),
        "content_closure_groups": st.content(real, plac, closure_groups(kp)),
        "room_closure_groups": st.room(a0, real, plac, closure_groups(kp)),
        "content_without_problems_lacking_docs": st.content(real[~np.isin(kp, list(detected_scipy))],
                                                            plac[~np.isin(kp, list(detected_scipy))],
                                                            groups[~np.isin(kp, list(detected_scipy))]),
    }
    # the bound, on the problems that have it
    gd_p = [p for p in pids if p in cells.get("GD", {}) and p in cells.get("GP", {}) and p in cells.get("A0", {})]
    gd_groups = np.array([g for p, g in zip(pids, group_keys) if p in set(gd_p)], dtype=object)
    gd_order = [p for p in pids if p in set(gd_p)]
    gd, gp, gd_a0 = (column(cells, c, gd_order) for c in ("GD", "GP", "A0"))
    result["bound"] = {"problems": len(gd_order), "expected": len(m["expected"].get("GD", [])),
                       "GD_vs_A0": st.paired_values(gd, gd_a0, gd_groups),
                       "GD_vs_GP": st.paired_values(gd, gp, gd_groups),
                       "GP_vs_A0": st.paired_values(gp, gd_a0, gd_groups)}
    if model == "qwen-7b":
        result["stored"] = stored_7b(kp, cells, design, groups)
    result["tokens"] = tokens(model)
    write_json(OUT / f"{model}.json", result)
    print(json.dumps({"model": model, "complete": len(kp), "gate": result["gate"]["verdict"],
                      "H_pp": result["gate"]["H_ctx_star_pp"], "content_pp": result["content"]["diff_pp"],
                      "content_ci": result["content"]["ci_pp"], "room_pp": result["room"]["diff_pp"]}, indent=1))


def _no_docs(pids: list[str]) -> set[str]:
    public = {r["problem_id"]: r for r in map(json.loads, (core.OUT / "retrieval_v2.jsonl").read_text().splitlines())}
    return {p for p in pids if not public[p]["sources"]["docs"]["units"]}


def stored_7b(kp: list[str], cells: dict, design: st.Design, groups: np.ndarray) -> dict:
    """7B only: N4 (each v2 arm against the stored arm of the old retriever), the stored A0 against the passage A0
    (answers and outcomes), and the gate with the stored A0 in place of the passage baseline (sensitivity)."""
    con = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
    stored = {(p, a): int(v) for p, a, v in con.execute(
        "SELECT problem_id, arm_id, passed FROM executions WHERE sample_idx=0 AND arm_id BETWEEN 0 AND 6 AND model_id=? "
        "AND decode_hash=(SELECT value FROM config WHERE key='frozen_decode_hash')",
        ("qwen2.5-coder-7b-instruct-awq@selfhost-vllm-colab-t4",))}
    stored_text = {h: t for h, t in con.execute("SELECT prompt_hash, raw_response FROM generations WHERE arm_id = 0")}
    con.close()
    ncon = sqlite3.connect(f"file:{core.WORK / 'qwen-7b' / 'adaptcode.db'}?mode=ro", uri=True)
    new_text = {h: t for h, t in ncon.execute("SELECT prompt_hash, raw_response FROM generations WHERE arm_id = 0")}
    ncon.close()
    shared = sorted(set(stored_text) & set(new_text))
    s = {a: np.array([stored.get((p, a), np.nan) for p in kp], dtype=float) for a in range(7)}
    a0 = column(cells, "A0", kp)
    R = np.column_stack([s[0]] + [column(cells, f"R{a}", kp) for a in range(1, 7)])
    ok = ~np.isnan(R).any(1)
    sub = st.Design(design.lib[ok], [design.keys[g] for g in design.group[ok]])
    return {"N4_v2_vs_stored_arm": {f"R{a}": st.paired_values(column(cells, f"R{a}", kp), s[a], groups) for a in range(1, 7)},
            "stored_arm_vs_A0": {f"arm{a}": st.paired_values(s[a], a0, groups) for a in range(1, 7)},
            "A0_answers": st.agreement([(stored_text[h], new_text[h]) for h in shared]),
            "A0_outcomes_N_vs_stored": st.paired_values(a0, s[0], groups),
            "gate_with_stored_A0": st.gate(R[ok], sub, ["stored A0"] + [f"R{a}" for a in range(1, 7)])}


def tokens(model: str) -> dict:
    con = sqlite3.connect(f"file:{core.WORK / model / 'adaptcode.db'}?mode=ro", uri=True)
    rows = con.execute("SELECT arm_id, SUM(tokens_in), SUM(tokens_out), COUNT(*), "
                       "SUM(finish_reason = 'length') FROM generations GROUP BY arm_id").fetchall()
    con.close()
    return {str(a): {"answers": n, "tokens_in": i, "tokens_out": o, "stopped_at_512": L} for a, i, o, n, L in rows}


def cmd_c3(args) -> None:
    """Gate check C3: 50 A0 answers of the model, chosen with seed 20261111, executed again in the same image;
    at least 49 must give the same verdict as the stored execution."""
    from adaptcode.config import load_config
    from adaptcode.sandbox.runner import INFRA, verify_many
    cfg = load_config(paths.MODELS / f"{args.model}.yaml")
    con = sqlite3.connect(f"file:{core.WORK / args.model / 'adaptcode.db'}?mode=ro", uri=True)
    rows = con.execute("SELECT e.problem_id, e.passed, g.code, q.test_code FROM executions e JOIN conditions c "
                       "USING(problem_id, arm_id, model_id, decode_hash, sample_idx) JOIN generations g "
                       "ON g.prompt_hash = c.prompt_hash AND g.model_id = c.model_id JOIN problems q USING(problem_id) "
                       "WHERE e.arm_id = 0 ORDER BY e.problem_id").fetchall()
    con.close()
    pick = np.random.default_rng(20261111).permutation(len(rows))[:50]
    chosen = [rows[i] for i in sorted(pick)]
    again: dict[str, dict] = {}
    verify_many(((r[0], r[2], r[3]) for r in chosen), cfg["sandbox"], cfg["sandbox"]["slots"],
                lambda key, res: again.__setitem__(key, res))
    same = sum(again[r[0]]["error_type"] != INFRA and int(again[r[0]]["passed"]) == r[1] for r in chosen)
    value = {"model": args.model, "re_executed": len(chosen), "same_verdict": same, "passes_C3": same >= 49,
             "differing": [r[0] for r in chosen if int(again[r[0]]["passed"]) != r[1]]}
    write_json(OUT / f"{args.model}_c3.json", value)
    print(json.dumps(value, indent=1))


def cmd_holm(_args) -> None:
    ps, names = [], []
    for model in MODELS:
        result = json.loads((OUT / f"{model}.json").read_text())
        ps.append(result["content"]["p_signflip"])
        names.append(model)
    adjusted = st.holm(ps)
    value = {m: {"p_signflip": p, "holm": h} for m, p, h in zip(names, ps, adjusted)}
    write_json(OUT / "holm.json", value)
    print(json.dumps(value, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("reproduce")
    a = sub.add_parser("analyse")
    a.add_argument("model", choices=MODELS)
    c = sub.add_parser("c3")
    c.add_argument("model", choices=MODELS)
    sub.add_parser("holm")
    args = ap.parse_args()
    {"reproduce": cmd_reproduce, "analyse": cmd_analyse, "c3": cmd_c3, "holm": cmd_holm}[args.step](args)


if __name__ == "__main__":
    main()
