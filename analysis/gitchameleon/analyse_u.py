"""Score GitChameleon answers and estimate paired effects by library group."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.gitchameleon import freeze_u  # noqa: E402
from analysis.gitchameleon import u_core as core  # noqa: E402

FREEZE = core.OUT / "freeze"
OUT = core.OUT / "analysis"
HIDDEN = paths.ARTIFACTS / "gitchameleon" / "sealed_hidden"
HIDDEN_INDEX = paths.ARTIFACTS / "gitchameleon" / "hidden_asset_index.json"
ATTEMPTS = 3
ADVANCE = {"D_minus_A0_pp": 3.0, "D_minus_P_pp": 2.0}


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    # newline only: str.splitlines() would split inside strings at U+2028 (N's amendment 1)
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def number(task_id: str) -> int:
    return int(task_id.split("/")[-1])


def conditions(model: str) -> list[dict]:
    return read_jsonl(FREEZE / model / "conditions.jsonl")


def answers(model: str) -> dict[str, dict]:
    """The merged answers, by prompt hash, after checking them against the committed merge record."""
    path = core.WORK / model / "generations.jsonl"
    record = json.loads((FREEZE.parent / "run" / model / "merged.json").read_text())
    if core.file_sha(path) != record["merged_sha256"]:
        raise SystemExit(f"{model}: the merged answers differ from the committed merge record")
    return {r["prompt_hash"]: r for r in read_jsonl(path)}


# scoring
def classify(task_id: str, result: dict) -> str:
    """Explicit classes; a timeout in the NumPy 1.21.0 image is named as such (evaluator's decision)."""
    if result.get("status") != "scored":
        return "unavailable"
    if result.get("reason") == "task_timeout_240_seconds":
        return ("timeout_in_numpy_1210_image" if task_id.split("/")[-1] in freeze_u.NUMPY_1210_TASKS
                else "timeout")
    return "passed" if result.get("passed") else "failed"


def cmd_score(args) -> None:
    from adaptcode.evaluation.conversation import accepted_module
    from adaptcode.evaluation.scoring import score as isolated_score
    from analysis.gitchameleon.prep_u import require_attested

    require_attested()
    assets = {row["path"]: row for row in json.loads(HIDDEN_INDEX.read_text())["files"]}
    by_hash = answers(args.model)
    jobs: dict[tuple[str, str], dict] = {}
    rows = []
    for c in conditions(args.model):
        raw = by_hash[c["prompt_hash"]]["raw_response"]
        module, extraction_error = accepted_module(raw)
        msha = core.sha_text(module)
        jobs.setdefault((c["task_id"], msha), {"module": module, "environment": c["environment"]})
        rows.append({**c, "module_sha256": msha, "extraction_error": extraction_error})
    out_dir = core.WORK / args.model / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    results = {}
    for (t, msha), job in sorted(jobs.items(), key=lambda kv: (number(kv[0][0]), kv[0][1])):
        asset = assets["dataset/hidden_tests/test_sample_" + t.split("/")[-1] + ".py"]
        raw = (HIDDEN / (asset["git_blob_sha1"] + ".py")).read_bytes()
        if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != asset["git_blob_sha1"]:
            raise SystemExit("official hidden pytest bytes differ from the pinned Git blob")
        spec = {"task_id": t, "environment": job["environment"], "module_sha256": msha, "experiment": "U",
                "model": args.model}
        path = out_dir / f"{number(t)}_{msha[:16]}.json"
        attempts = json.loads(path.read_text()) if path.exists() else []
        while (not attempts or attempts[-1]["result"]["status"] == "unavailable") and len(attempts) < ATTEMPTS:
            attempts.append(isolated_score(spec, job["module"], raw.decode()))
            path.write_text(json.dumps(attempts, sort_keys=True) + "\n")
        last = attempts[-1]
        results[(t, msha)] = {"status": last["result"]["status"], "passed": last["result"]["passed"],
                              "reason": last["result"]["reason"], "class": classify(t, last["result"]),
                              "attempts": len(attempts), "receipt_sha256": last["receipt_sha256"],
                              "elapsed_ms": last["elapsed_ms"]}
        print(json.dumps({"task": t, "module": msha[:12], **{k: results[(t, msha)][k] for k in ("class", "attempts")}}),
              flush=True)
    scored = [{**r, **results[(r["task_id"], r["module_sha256"])]} for r in rows]
    path = OUT / f"{args.model}_scores.jsonl"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in scored))
    print(json.dumps({"cells": len(scored), "distinct_jobs": len(jobs),
                      "classes": {k: sum(r["class"] == k for r in scored) for k in sorted({r["class"] for r in scored})}}))


# analysis
def contrast(cells: dict, tasks: list[dict], a: str, b: str) -> dict:
    """a minus b over the tasks, by E's statistics (whole library groups, seed 20261026). A pair whose two
    modules are byte-identical counts as zero difference whether or not it was scored; any other pair
    without a score is left out of the estimate, listed, and the estimate is also given with each such pair
    counted for and against condition a."""
    from adaptcode.evaluation.stats import paired
    va, vb, missing, groups = [], [], [], []
    for t in tasks:
        x, y = cells[(t["task_id"], a)], cells[(t["task_id"], b)]
        groups.append(t["group_id"])
        if x["module_sha256"] == y["module_sha256"]:
            v = x["passed"] if x["status"] == "scored" else (y["passed"] if y["status"] == "scored" else False)
            va.append(float(bool(v)))
            vb.append(float(bool(v)))
        elif x["status"] != "scored" or y["status"] != "scored":
            va.append(np.nan)
            vb.append(np.nan)
            missing.append(t["task_id"])
        else:
            va.append(float(bool(x["passed"])))
            vb.append(float(bool(y["passed"])))
    va, vb, g = np.array(va), np.array(vb), np.array(groups, dtype=object)
    out = paired(va, vb, g)
    out["unscored_pairs"] = missing
    if missing:
        hi, lo = va.copy(), va.copy()
        hb, lb = vb.copy(), vb.copy()
        miss = np.isnan(va)
        hi[miss], hb[miss] = 1.0, 0.0
        lo[miss], lb[miss] = 0.0, 1.0
        out["bounds_pp"] = [100 * float((lo - lb).mean()), 100 * float((hi - hb).mean())]
    out["ci_pp"] = list(out.get("ci_pp", []))
    return out


def exposed_tasks(path: Path | None = None, *, roster: set[str] | None = None) -> set[str]:
    """Read 58 unique prior-exposure IDs, or a full task_id/exposed mask."""
    import csv
    import re

    def unique_keys(pairs):
        result = dict(pairs)
        if len(result) != len(pairs):
            raise ValueError("duplicate key in exposure mask")
        return result

    path = Path(path) if path else core.exposure_path()
    with path.open(encoding="utf-8", newline="") as stream:
        if path.suffix.lower() == ".csv":
            reader = csv.DictReader(stream)
            if sorted(reader.fieldnames or []) not in (["task_id"], ["exposed", "task_id"]):
                raise ValueError("expected task_id and optional exposed columns")
            rows = list(reader)
        else:
            rows = json.load(stream, object_pairs_hook=unique_keys)
            if isinstance(rows, dict):
                rows = rows["task_ids"] if set(rows) == {"task_ids"} else [
                    {"task_id": key, "exposed": val} for key, val in rows.items()
                ]
    if not isinstance(rows, list):
        raise ValueError("expected a list of exposure records")
    exposed, seen = set(), set()
    for row in rows:
        if isinstance(row, str):
            row = {"task_id": row}
        if not isinstance(row, dict) or set(row) - {"task_id", "exposed"}:
            raise ValueError("invalid exposure record")
        key = row.get("task_id")
        flag = str(row.get("exposed", True)).lower()
        if not isinstance(key, str) or not re.fullmatch(r"gitchameleon2/(0|[1-9][0-9]*)", key) or key in seen:
            raise ValueError("invalid or duplicate exposure task_id")
        if flag not in {"true", "false", "1", "0"}:
            raise ValueError("invalid exposure indicator")
        seen.add(key)
        if flag in {"true", "1"}:
            exposed.add(key)
    if len(exposed) != 58:
        raise ValueError("expected exactly 58 exposed tasks")
    if roster is not None and (not seen <= roster or (seen != exposed and seen != roster)):
        raise ValueError("expected 58 roster IDs or a mask over the complete roster")
    return exposed


def population(model: str, primary: bool) -> list[dict]:
    rows = [c for c in conditions(model) if c["condition"] == "A0"]
    return [r for r in rows if not (primary and r["numpy_1210_image"])]


def cmd_analyse(args) -> None:
    from adaptcode.evaluation.stats import holm
    scored = read_jsonl(OUT / f"{args.model}_scores.jsonl")
    cells = {(r["task_id"], r["condition"]): r for r in scored}
    result = {"model": args.model}
    for name, primary in (("primary_175", True), ("sensitivity_184", False)):
        tasks = population(args.model, primary)
        d_a0, d_p = contrast(cells, tasks, "D", "A0"), contrast(cells, tasks, "D", "P")
        h = holm([d_a0["p_signflip"], d_p["p_signflip"]])
        result[name] = {"tasks": len(tasks), "D_minus_A0": {**d_a0, "holm": h[0]}, "D_minus_P": {**d_p, "holm": h[1]},
                        "P_minus_A0": contrast(cells, tasks, "P", "A0"),
                        "pass_rates": {c: float(np.mean([bool(cells[(t["task_id"], c)]["passed"]) for t in tasks]))
                                       for c in freeze_u.CONDITIONS}}
    exposed = exposed_tasks(args.exposure_mask, roster={t["task_id"] for t in population(args.model, False)})
    unexposed = [t for t in population(args.model, True) if t["task_id"] not in exposed]
    result["primary_without_exposed_tasks"] = {"tasks": len(unexposed),
                                               "D_minus_A0": contrast(cells, unexposed, "D", "A0"),
                                               "D_minus_P": contrast(cells, unexposed, "D", "P")}
    result["numpy_1210_tasks"] = {t: {c: cells[(f"gitchameleon2/{t}", c)]["class"] for c in freeze_u.CONDITIONS}
                                  for t in freeze_u.NUMPY_1210_TASKS}
    result["classes"] = {c: {k: sum(1 for r in scored if r["condition"] == c and r["class"] == k)
                             for k in sorted({r["class"] for r in scored})} for c in freeze_u.CONDITIONS}
    result["extraction_errors"] = {c: sum(1 for r in scored if r["condition"] == c and r["extraction_error"])
                                   for c in freeze_u.CONDITIONS}
    by_library = {}
    for t in population(args.model, True):
        lib = t["group_id"]
        for c in freeze_u.CONDITIONS:
            by_library.setdefault(lib, {}).setdefault(c, []).append(bool(cells[(t["task_id"], c)]["passed"]))
    result["by_library_group"] = {g: {c: {"n": len(v), "passed": sum(v)} for c, v in cs.items()}
                                  for g, cs in sorted(by_library.items())}
    write_json(OUT / f"{args.model}.json", result)
    p = result["primary_175"]
    print(json.dumps({"model": args.model, "D-A0": p["D_minus_A0"]["diff_pp"], "D-P": p["D_minus_P"]["diff_pp"],
                      "ci_D-A0": p["D_minus_A0"]["ci_pp"], "ci_D-P": p["D_minus_P"]["ci_pp"]}, indent=1))


def cmd_screen(_args) -> None:
    value = {}
    for model in freeze_u.MODELS:
        p = json.loads((OUT / f"{model}.json").read_text())["primary_175"]
        a, b = p["D_minus_A0"]["diff_pp"], p["D_minus_P"]["diff_pp"]
        value[model] = {"D_minus_A0_pp": a, "D_minus_P_pp": b,
                        "meets": a >= ADVANCE["D_minus_A0_pp"] and b >= ADVANCE["D_minus_P_pp"]}
    value["decision"] = "advance" if any(v["meets"] for v in value.values() if isinstance(v, dict)) else "stop"
    write_json(OUT / "screen.json", value)
    print(json.dumps(value, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("score", "analyse"):
        s = sub.add_parser(name)
        s.add_argument("model", choices=freeze_u.MODELS)
        if name == "analyse":
            s.add_argument("--exposure-mask", type=Path, help="prior-exposure JSON or CSV")
    sub.add_parser("screen")
    args = ap.parse_args()
    {"score": cmd_score, "analyse": cmd_analyse, "screen": cmd_screen}[args.step](args)


if __name__ == "__main__":
    main()
