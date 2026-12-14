"""Score the version-pinned arms and replay three task families from saved verdicts."""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.mixed_workload import freeze_c as fc  # noqa: E402
from analysis.mixed_workload import policy_c as pc  # noqa: E402

RES = paths.MIXED_WORKLOAD / "part_c"
MERGED = fc.WORK / "generations.jsonl"
N7B_SPLIT = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "split"
B_SCORES = paths.CONTROLS / "part_b" / "scores.jsonl"
U_SCORES = paths.GITCHAMELEON / "analysis" / "qwen-7b_scores.jsonl"
U_CONDITIONS = paths.GITCHAMELEON / "freeze" / "qwen-7b" / "conditions.jsonl"
N_CONDITIONS = paths.DS1000 / "freeze" / "qwen-7b" / "conditions.jsonl"
HIDDEN = paths.ARTIFACTS / "gitchameleon" / "sealed_hidden"
HIDDEN_INDEX = paths.ARTIFACTS / "gitchameleon" / "hidden_asset_index.json"
ATTEMPTS = 3                       # an infrastructure miss is tried at most twice more
JOB_CEILING = 3400                 # hidden scoring jobs, attempts included
POPULATIONS = ("primary", "sensitivity_184")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def sha_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


# the freeze
def verify_freeze() -> dict:
    """Every frozen file and pinned input record must still have the bytes of the freeze manifest."""
    manifest = json.loads((fc.OUT / "freeze_manifest.json").read_text())
    changed = [rel for group in ("files", "input_records") for rel, want in manifest[group].items()
               if sha_file(DEMO / rel) != want]
    changed += [name for name, want in manifest["records"].items() if sha_file(fc.OUT / name) != want]
    if changed:
        raise SystemExit(f"these files differ from the freeze manifest: {changed}")
    return manifest


def committed(record: Path, what: str) -> dict:
    if not record.exists():
        raise SystemExit(f"{record} is missing: commit {what} first")
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(record)], cwd=DEMO, capture_output=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(record)], cwd=DEMO, capture_output=True, text=True)
    if tracked.returncode != 0 or dirty.stdout.strip():
        raise SystemExit(f"{what} is not committed")
    return json.loads(record.read_text())


def committed_merge() -> dict:
    value = committed(RES / "run" / "merged.json", "the merge record")
    if sha_file(MERGED) != value["merged_sha256"]:
        raise SystemExit("the merged answers differ from the committed merge record")
    if value["manifest_sha256"] != sha_file(fc.OUT / "manifest_answers.json"):
        raise SystemExit("the merge record names another split than the frozen one")
    return value


# merge record
def cmd_record(_args) -> None:
    """After `pieces.py merge` wrote the merged answers and `run/merge_report.json`: copy the session
    records and logs and write `run/merged.json` (checksums of the manifest, the merged answers, every
    attempt file and every returned download; the canary compared with the first DS-1000 7B session)."""
    split, run = fc.WORK / "split", RES / "run"
    report = json.loads((run / "merge_report.json").read_text())
    (run / "logs").mkdir(parents=True, exist_ok=True)
    if (run / "sessions").exists():
        shutil.rmtree(run / "sessions")
    shutil.copytree(split / "sessions", run / "sessions")
    for f in glob.glob(str(split / "logs" / "*.log")):
        shutil.copy(f, run / "logs")
    rows = read_jsonl(MERGED)
    conditions = read_jsonl(fc.OUT / "conditions.jsonl")
    if sorted(r["prompt_hash"] for r in rows) != sorted(c["prompt_hash"] for c in conditions):
        raise SystemExit("the merged answers are not exactly one answer per frozen prompt")
    rec = {"experiment": "W part C", "model": fc.MODEL, "manifest_sha256": sha_file(split / "manifest.json"),
           "merged_path": str(MERGED.relative_to(DEMO)), "merged_sha256": sha_file(MERGED), "rows": len(rows),
           "merge_report_sha256": sha_file(run / "merge_report.json"),
           "sessions": [{k: s.get(k) for k in ("session", "account", "outcome", "kv_cache")} for s in report["sessions"]],
           "interrupted_attempts": report.get("interrupted_attempts", []),
           "attempt_files": {str(Path(f).relative_to(split)): sha_file(f)
                             for f in sorted(glob.glob(str(split / "attempts" / "*" / "*.jsonl")))},
           "returned_downloads": {Path(f).name: sha_file(f)
                                  for f in sorted(glob.glob(str(fc.WORK / "returned" / "*.tar.gz")))},
           "answers_at_token_limit": sum(r.get("finish_reason") == "length" for r in rows),
           "note": "committed before any hidden test of part C's answers is run"}
    if rec["merged_sha256"] != report["merged"]["sha256"]:
        raise SystemExit("the merge report names another merged file")
    own = sorted(glob.glob(str(split / "attempts" / "canary" / "*.jsonl")))
    ref = sorted(glob.glob(str(N7B_SPLIT / "attempts" / "canary" / "*.jsonl")))
    rec["canary_against_N_first_7b_session"] = []
    if own and ref:
        b = {r["key"]: (r["raw_response"], r["output_ids_sha256"]) for r in read_jsonl(ref[0]) if r.get("kind") == "answer"}
        for o in own:
            a = {r["key"]: (r["raw_response"], r["output_ids_sha256"]) for r in read_jsonl(o) if r.get("kind") == "answer"}
            both = set(a) & set(b)
            rec["canary_against_N_first_7b_session"].append(
                {"own": Path(o).name, "reference": Path(ref[0]).name, "pairs": len(both),
                 "same_text": sum(a[h][0] == b[h][0] for h in both),
                 "same_token_ids": sum(a[h][1] == b[h][1] for h in both)})
    write_json(run / "merged.json", rec)
    print(json.dumps({k: rec[k] for k in ("merged_sha256", "rows", "sessions", "canary_against_N_first_7b_session",
                                          "answers_at_token_limit")}, indent=1))


# score
def verdict(row: dict) -> float:
    """1 passed, 0 failed (a timeout is a failure, as in U), NaN when the scorer gave no verdict."""
    if row["status"] != "scored":
        return float("nan")
    return float(bool(row["passed"]))


def cmd_score(_args) -> None:
    from adaptcode.evaluation.conversation import accepted_module
    from adaptcode.evaluation.scoring import score as isolated_score
    from analysis.gitchameleon import analyse_u
    from analysis.gitchameleon import u_core as core
    from analysis.gitchameleon.prep_u import require_attested

    verify_freeze()
    committed_merge()
    require_attested()
    assets = {row["path"]: row for row in json.loads(HIDDEN_INDEX.read_text())["files"]}
    by_hash = {r["prompt_hash"]: r for r in read_jsonl(MERGED)}
    jobs: dict[tuple[str, str], dict] = {}
    rows = []
    for c in read_jsonl(fc.OUT / "conditions.jsonl"):
        answer = by_hash[c["prompt_hash"]]
        module, extraction_error = accepted_module(answer["raw_response"])
        msha = core.sha_text(module)
        jobs.setdefault((c["task_id"], msha), {"module": module, "environment": c["environment"]})
        rows.append({k: c[k] for k in ("task_id", "arm_id", "prompt_hash", "prompt_tokens", "group_id", "environment",
                                       "numpy_1210_image")}
                    | {"module_sha256": msha, "extraction_error": extraction_error,
                       "tokens_out": answer.get("tokens_out"), "finish_reason": answer.get("finish_reason")})
    out_dir = fc.WORK / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    spent = sum(len(json.loads(p.read_text())) for p in out_dir.glob("*.json"))
    results = {}
    for (t, msha), job in sorted(jobs.items(), key=lambda kv: (analyse_u.number(kv[0][0]), kv[0][1])):
        asset = assets["dataset/hidden_tests/test_sample_" + t.split("/")[-1] + ".py"]
        raw = (HIDDEN / (asset["git_blob_sha1"] + ".py")).read_bytes()
        if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != asset["git_blob_sha1"]:
            raise SystemExit("official hidden pytest bytes differ from the pinned Git blob")
        spec = {"task_id": t, "environment": job["environment"], "module_sha256": msha, "experiment": "W part C",
                "model": fc.MODEL}
        path = out_dir / f"{analyse_u.number(t)}_{msha[:16]}.json"
        attempts = json.loads(path.read_text()) if path.exists() else []
        while (not attempts or attempts[-1]["result"]["status"] == "unavailable") and len(attempts) < ATTEMPTS:
            if spent >= JOB_CEILING:
                raise SystemExit(f"the ceiling of {JOB_CEILING} hidden scoring jobs is reached")
            attempts.append(isolated_score(spec, job["module"], raw.decode()))
            spent += 1
            path.write_text(json.dumps(attempts, sort_keys=True) + "\n")
        last = attempts[-1]
        results[(t, msha)] = {"status": last["result"]["status"], "passed": last["result"]["passed"],
                              "reason": last["result"]["reason"], "class": analyse_u.classify(t, last["result"]),
                              "attempts": len(attempts), "receipt_sha256": last["receipt_sha256"],
                              "elapsed_ms": last["elapsed_ms"]}
        print(json.dumps({"task": t, "module": msha[:12], **{k: results[(t, msha)][k] for k in ("class", "attempts")}}),
              flush=True)
    scored = [{**r, **results[(r["task_id"], r["module_sha256"])]} for r in rows]
    (RES / "scores.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in scored))
    classes = sorted({r["class"] for r in scored})
    summary = {"cells": len(scored), "distinct_jobs": len(jobs), "scoring_attempts": spent,
               "classes": {k: sum(r["class"] == k for r in scored) for k in classes},
               "classes_by_arm": {str(a): {k: sum(r["class"] == k and r["arm_id"] == a for r in scored) for k in classes}
                                  for a in sorted(fc.ARMS)},
               "extraction_errors": sum(bool(r["extraction_error"]) for r in scored),
               "answers_at_token_limit": sum(r["finish_reason"] == "length" for r in scored),
               "scores_sha256": sha_file(RES / "scores.jsonl")}
    write_json(RES / "run" / "scoring.json", summary)
    print(json.dumps(summary, indent=1))


# data
def key_index(cluster: str, flag: bool) -> int:
    from adaptcode.l1.features import rules
    return 2 * rules()["libraries"].index(cluster) + int(flag)


def key_names() -> list[str]:
    from adaptcode.l1.features import rules
    return [f"{c}|{'pinned' if f else 'not pinned'}" for c in rules()["libraries"] for f in (False, True)]


def assemble(requests: list[dict], verdicts: dict, tokens: dict) -> dict:
    """The arrays of the replay from the request rows (`prep_c.requests()`), the verdicts and the prompt
    tokens, both keyed by (family, id, arm). A missing verdict is NaN."""
    from adaptcode.l1.features import features
    n = len(requests)
    R, T = np.full((n, pc.N_ARMS), np.nan), np.full((n, pc.N_ARMS), np.nan)
    for i, r in enumerate(requests):
        for a in range(pc.N_ARMS):
            R[i, a] = verdicts.get((r["family"], r["id"], a), np.nan)
            T[i, a] = tokens.get((r["family"], r["id"], a), np.nan)
    flag = np.array([bool(r["flag"]) for r in requests])
    X = np.stack([np.append(features(r["text"]), float(r["flag"])) for r in requests])
    return {"ids": [r["id"] for r in requests], "R": R, "T": T,
            "family": np.array([r["family"] for r in requests], dtype=object),
            "group": np.array([f"{r['family']}:{r['group']}" for r in requests], dtype=object),
            "fold": np.array([int(r["fold"]) for r in requests]), "flag": flag,
            "key": np.array([key_index(r["cluster"], r["flag"]) for r in requests]), "X": X,
            "primary": np.array([bool(r.get("primary", True)) for r in requests])}


def load() -> dict:
    """The three families: the DS-1000 7B matrix (A0 and R1 to R6), HumanEval and MBPP scores, and for the version-pinned
    family the saved GitChameleon A0 scores with mixed-workload scores for arms 1 to 6."""
    from analysis.ds1000 import analyse_n
    from analysis.mixed_workload import prep_c
    requests = prep_c.requests()
    verdicts, tokens = {}, {}
    # DS-1000
    cells = analyse_n.model_matrix("qwen-7b")["cells"]
    for a in range(pc.N_ARMS):
        for pid, v in cells.get("A0" if a == 0 else f"R{a}", {}).items():
            verdicts[("ds1000", pid, a)] = float(v)
    con = sqlite3.connect(f"file:{prep_c.N_DB}?mode=ro", uri=True)
    tokens_of = dict(con.execute("SELECT prompt_hash, tokens_in FROM generations WHERE sample_idx = 0"))
    con.close()
    for r in read_jsonl(N_CONDITIONS):
        if r["arm_id"] <= 6 and r["prompt_hash"] in tokens_of:
            tokens[("ds1000", r["problem_id"], r["arm_id"])] = float(tokens_of[r["prompt_hash"]])
    # control
    for r in read_jsonl(B_SCORES):
        if r["class"] != "infrastructure":
            verdicts[("control", r["task_id"], r["arm_id"])] = float(r["class"] == "pass")
        tokens[("control", r["task_id"], r["arm_id"])] = float(r["prompt_tokens"])
    # version-pinned
    for r in read_jsonl(U_SCORES):
        if r["condition"] == "A0":
            verdicts[("version_pinned", r["task_id"], 0)] = verdict(r)
            tokens[("version_pinned", r["task_id"], 0)] = float(r["prompt_tokens"])
    scores = read_jsonl(RES / "scores.jsonl")
    if sha_file(RES / "scores.jsonl") != json.loads((RES / "run" / "scoring.json").read_text())["scores_sha256"]:
        raise SystemExit("scores.jsonl differs from its scoring record")
    for r in scores:
        verdicts[("version_pinned", r["task_id"], r["arm_id"])] = verdict(r)
        tokens[("version_pinned", r["task_id"], r["arm_id"])] = float(r["prompt_tokens"])
    data = assemble(requests, verdicts, tokens)
    if np.isnan(data["T"]).any():
        raise SystemExit("a request lacks the prompt tokens of an arm")
    return data


def population(data: dict, name: str) -> np.ndarray:
    """Primary: every DS-1000 and control task, and the 175 version-pinned tasks outside the NumPy 1.21.0
    image. Sensitivity: all 184 version-pinned tasks."""
    return np.ones(len(data["ids"]), dtype=bool) if name == "sensitivity_184" else data["primary"].copy()


def eligible(data: dict, name: str) -> tuple[np.ndarray, dict]:
    pop = population(data, name)
    comp = pc.completeness(data["R"], data["family"], pop, data["ids"])
    return pop & ~np.isnan(data["R"]).any(axis=1), comp


# replay
def cmd_replay(args) -> None:
    verify_freeze()
    data = load()
    record = {"seeds": list(pc.SEEDS), "epochs": pc.EPOCHS, "folds": pc.K_FOLDS, "learners": list(pc.LEARNERS),
              "key_names": key_names(), "populations": {}}
    for name in POPULATIONS:
        ok, comp = eligible(data, name)
        got = pc.replay(data["R"], data["key"], data["X"], data["fold"], ok, n_keys=len(key_names()),
                        workers=args.workers)
        path = RES / f"replay_{name}.npz"
        np.savez_compressed(path, eligible=ok, fallback=got["fallback"],
                            **{f"chosen_{k}": v for k, v in got["chosen"].items()})
        record["populations"][name] = {"completeness": comp, "eligible_requests": int(ok.sum()),
                                       "file": path.name, "sha256": sha_file(path)}
        print(json.dumps({name: record["populations"][name]["eligible_requests"]}), flush=True)
    write_json(RES / "replay.json", record)


def cmd_analyse(_args) -> None:
    verify_freeze()
    data = load()
    record = json.loads((RES / "replay.json").read_text())
    out = {"scope": "an offline replay with ten training passes and grouped held-out evaluation, on development "
                    "data; the intervals hold the fitted policies fixed and do not cover the learning procedure; "
                    "the 50 seeds are not independent samples",
           "primary_policy": pc.PRIMARY, "key_names": key_names()}
    for name in POPULATIONS:
        entry = record["populations"][name]
        path = RES / entry["file"]
        if sha_file(path) != entry["sha256"]:
            raise SystemExit(f"{path.name} differs from the replay record")
        z = np.load(path)
        ok, comp = eligible(data, name)
        if not np.array_equal(ok, z["eligible"]):
            raise SystemExit("the eligible requests changed since the replay")
        chosen = {k: z[f"chosen_{k}"] for k in pc.LEARNERS}
        result = pc.analyse(data, chosen, z["fallback"], ok)
        result["completeness"] = comp
        result["stopped_families"] = [f for f, c in comp.items() if c["stopped"]]
        pc.withhold(result, result["stopped_families"])
        out[name] = result
    write_json(RES / "results.json", out)
    p = out["primary"]
    block = p["learners"][pc.PRIMARY]
    print(json.dumps({"requests": p["requests"], "stopped_families": p["stopped_families"],
                      "statements": block["statements"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("record", "score", "analyse"):
        sub.add_parser(name)
    r = sub.add_parser("replay")
    r.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    args = ap.parse_args()
    {"record": cmd_record, "score": cmd_score, "replay": cmd_replay, "analyse": cmd_analyse}[args.step](args)


if __name__ == "__main__":
    main()
