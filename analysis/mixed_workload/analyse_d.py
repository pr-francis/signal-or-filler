"""Replay the DS-1000 and control stream with execution or test feedback."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sqlite3
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.mixed_workload import policy_c as pc  # noqa: E402
from analysis.mixed_workload import policy_d as pd  # noqa: E402

RES = paths.MIXED_WORKLOAD / "part_d"
FREEZE = RES / "freeze"
N_DB = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "adaptcode.db"
FULL_DB = paths.ARTIFACTS / "full" / "adaptcode.db"
N_CONDITIONS = paths.DS1000 / "freeze" / "qwen-7b" / "conditions.jsonl"
B_SCORES = paths.CONTROLS / "part_b" / "scores.jsonl"
# the replays of section 5: (data set, feedback condition). The stream is the main analysis; the two
# DS-1000 replays are the rows promised on 10 November, kept as a description (section 9).
JOBS = [("stream", "verdict"), ("stream", "ran"), ("stream", "constant"), ("stream", "ran_live"),
        ("ds1000_n", "verdict"), ("ds1000_n", "ran"), ("ds1000_stored", "verdict"), ("ds1000_stored", "ran")]
DATASETS = ("stream", "ds1000_n", "ds1000_stored")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").split("\n") if line.strip()]


def sha_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# the freeze
def verify_freeze(manifest_path: Path | None = None, root: Path = DEMO) -> dict:
    """Every frozen file and pinned input record must still have the bytes of the freeze manifest."""
    manifest_path = FREEZE / "freeze_manifest.json" if manifest_path is None else manifest_path
    manifest = json.loads(manifest_path.read_text())
    changed = [rel for group in ("files", "input_records") for rel, want in manifest[group].items()
               if sha_file(root / rel) != want]
    changed += [name for name, want in manifest["records"].items() if sha_file(manifest_path.parent / name) != want]
    if changed:
        raise SystemExit(f"these files differ from the freeze manifest: {changed}")
    return manifest


# data
def requests() -> list[dict]:
    """Part C's request rows (text, group, fold, version flag, L1 cluster) for DS-1000 and the control, in
    part C's order. No outcome is involved."""
    from analysis.mixed_workload import prep_c
    return [r for r in prep_c.requests() if r["family"] in pd.FAMILIES]


def ds1000_cells(db: Path) -> dict:
    """Arms 0 to 6 of a DS-1000 execution database under its frozen model and decoding: the hidden-test
    verdict, the stored `exec_success` and `error_type`, and the prompt tokens, by (problem, arm). An
    infrastructure failure was never stored, so its cell is simply missing."""
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    model_id = con.execute("SELECT value FROM config WHERE key='frozen_model_id'").fetchone()[0]
    dh = con.execute("SELECT value FROM config WHERE key='frozen_decode_hash'").fetchone()[0]
    cells = {(p, int(a)): {"passed": int(v), "exec_success": int(s), "error_type": e}
             for p, a, v, s, e in con.execute(
                 "SELECT problem_id, arm_id, passed, exec_success, error_type FROM executions "
                 "WHERE model_id=? AND decode_hash=? AND sample_idx=0 AND arm_id BETWEEN 0 AND 6", (model_id, dh))}
    tokens = {(p, int(a)): float(t) for p, a, t in con.execute(
        "SELECT c.problem_id, c.arm_id, g.tokens_in FROM conditions c JOIN generations g "
        "ON g.prompt_hash = c.prompt_hash AND g.model_id = c.model_id AND g.sample_idx = c.sample_idx "
        "WHERE c.model_id=? AND c.decode_hash=? AND c.sample_idx=0 AND c.arm_id BETWEEN 0 AND 6", (model_id, dh))}
    con.close()
    return {"cells": cells, "tokens": tokens}


def control_cells(rows: list[dict]) -> dict:
    """Part B's score rows: the verdict, the proxy inputs (`class`, `error`) and the prompt tokens, by
    (task, arm)."""
    cells = {(r["task_id"], int(r["arm_id"])): {"class": r["class"], "error": r.get("error") or ""} for r in rows}
    tokens = {(r["task_id"], int(r["arm_id"])): float(r["prompt_tokens"]) for r in rows}
    return {"cells": cells, "tokens": tokens}


def assemble(rows: list[dict], ds: dict, control: dict | None) -> dict:
    """The arrays of one data set from the request rows and the stored cells. R is the verdict, P the proxy
    of section 2, P_live the proxy under the technical specification's rule; NaN where a cell is missing."""
    from analysis.mixed_workload import analyse_c as ac
    verdicts, ran, ran_live, tokens = {}, {}, {}, {}
    for (pid, a), c in ds["cells"].items():
        verdicts[("ds1000", pid, a)] = float(c["passed"])
        ran[("ds1000", pid, a)] = pd.ran_ds1000(c["exec_success"], c["error_type"])
        ran_live[("ds1000", pid, a)] = pd.ran_ds1000(c["exec_success"], c["error_type"], live=True)
    for (pid, a), t in ds["tokens"].items():
        tokens[("ds1000", pid, a)] = t
    if control is not None:
        for (tid, a), c in control["cells"].items():
            if c["class"] != "infrastructure":
                verdicts[("control", tid, a)] = float(c["class"] == "pass")
            ran[("control", tid, a)] = pd.ran_control(c["class"], c["error"])
            ran_live[("control", tid, a)] = pd.ran_control(c["class"], c["error"], live=True)
        for (tid, a), t in control["tokens"].items():
            tokens[("control", tid, a)] = t
    data = ac.assemble(rows, verdicts, tokens)
    n = len(rows)
    P, PL = np.full((n, pc.N_ARMS), np.nan), np.full((n, pc.N_ARMS), np.nan)
    has_live = np.zeros((n, pc.N_ARMS), dtype=bool)
    for i, r in enumerate(rows):
        for a in range(pc.N_ARMS):
            k = (r["family"], r["id"], a)
            P[i, a] = ran.get(k, np.nan)
            PL[i, a] = ran_live.get(k, np.nan)
            has_live[i, a] = k in ran_live
    data.update(P=P, P_live=PL, no_feedback=has_live & np.isnan(PL) & ~np.isnan(P))
    return data


def load() -> dict:
    """The three data sets of section 5: the stream (DS-1000 on N's 7B matrix with the control), and DS-1000
    alone on N's 7B matrix and on the stored matrix."""
    from analysis.ds1000 import analyse_n
    rows = requests()
    ds_rows = [r for r in rows if r["family"] == "ds1000"]
    n7b = ds1000_cells(N_DB)
    # the verdicts and prompt tokens of N's matrix exactly as part C read them
    cells = analyse_n.model_matrix("qwen-7b")["cells"]
    for a in range(pc.N_ARMS):
        for pid, v in cells.get("A0" if a == 0 else f"R{a}", {}).items():
            if n7b["cells"].get((pid, a), {}).get("passed") != int(v):
                raise SystemExit(f"{pid} arm {a}: the execution row differs from N's matrix")
    con = sqlite3.connect(f"file:{N_DB}?mode=ro", uri=True)
    tokens_of = dict(con.execute("SELECT prompt_hash, tokens_in FROM generations WHERE sample_idx = 0"))
    con.close()
    n7b["tokens"] = {(r["problem_id"], r["arm_id"]): float(tokens_of[r["prompt_hash"]])
                     for r in read_jsonl(N_CONDITIONS) if r["arm_id"] <= 6 and r["prompt_hash"] in tokens_of}
    control = control_cells(read_jsonl(B_SCORES))
    out = {"stream": assemble(rows, n7b, control), "ds1000_n": assemble(ds_rows, n7b, None),
           "ds1000_stored": assemble(ds_rows, ds1000_cells(FULL_DB), None)}
    for name, data in out.items():
        ok, comp = pd.completeness(data["R"], data["P"], data["family"], data["ids"])
        if np.isnan(data["T"][ok]).any():
            raise SystemExit(f"{name}: a request lacks the prompt tokens of an arm")
        pd.check_proxy(data["R"], data["P"], ok)
        pd.check_proxy(data["R"], np.where(np.isnan(data["P_live"]), 1.0, data["P_live"]), ok)
        data["eligible"], data["completeness"] = ok, comp
    return out


def key_names() -> list[str]:
    from analysis.mixed_workload import analyse_c as ac
    return ac.key_names()


def cpu_seconds() -> float:
    """CPU time of this process and of its finished worker processes, user and system."""
    me, kids = resource.getrusage(resource.RUSAGE_SELF), resource.getrusage(resource.RUSAGE_CHILDREN)
    return me.ru_utime + me.ru_stime + kids.ru_utime + kids.ru_stime


# replay
def cmd_replay(args) -> None:
    verify_freeze()
    record_path = RES / "replay.json"
    if record_path.exists():
        raise SystemExit(f"{record_path} exists; the replay is run once")
    datasets = load()
    n_keys = len(key_names())
    record = {"seeds": list(pc.SEEDS), "epochs": pc.EPOCHS, "folds": pc.K_FOLDS, "learners": list(pc.LEARNERS),
              "key_names": key_names(), "cpu_ceiling_seconds": pd.CPU_CEILING_S, "workers": args.workers,
              "datasets": {name: {"completeness": d["completeness"], "eligible_requests": int(d["eligible"].sum()),
                                  "answers_with_no_feedback_under_the_live_rule":
                                      int(d["no_feedback"][d["eligible"]].sum())} for name, d in datasets.items()},
              "jobs": []}
    start = cpu_seconds()
    for dataset, condition in JOBS:
        used = cpu_seconds() - start
        if not pd.within_ceiling(used):
            record["stopped"] = f"the CPU ceiling was reached before {dataset}/{condition}"
            break
        d = datasets[dataset]
        F = pd.feedback(d["R"], d["P"], d["P_live"])[condition]
        got = pd.replay(condition, F, d["key"], d["X"], d["fold"], d["eligible"], n_keys=n_keys, workers=args.workers)
        path = RES / f"replay_{dataset}_{condition}.npz"
        np.savez_compressed(path, eligible=d["eligible"], fallback=got["fallback"],
                            **{f"chosen_{k}": v for k, v in got["chosen"].items()})
        job = {"dataset": dataset, "condition": condition, "file": path.name, "sha256": sha_file(path),
               "cpu_seconds": round(cpu_seconds() - start - used, 1)}
        record["jobs"].append(job)
        print(json.dumps(job), flush=True)
    record["cpu_seconds_total"] = round(cpu_seconds() - start, 1)
    write_json(record_path, record)
    print(json.dumps({"cpu_seconds_total": record["cpu_seconds_total"], "jobs": len(record["jobs"])}))


def cmd_analyse(_args) -> None:
    verify_freeze()
    start = cpu_seconds()
    datasets = load()
    record = json.loads((RES / "replay.json").read_text())
    if "stopped" in record:
        raise SystemExit(record["stopped"])
    out = {"scope": "an offline replay with ten training passes and grouped held-out evaluation, on development "
                    "data; a bounded, lower-priority development diagnostic; the intervals hold the fitted policies "
                    "fixed and do not cover the learning procedure; the 50 seeds are not independent samples; "
                    "the 'it ran' signal is execution inside the benchmark's hidden-test harness, on the "
                    "benchmark's hidden inputs, and is not what a deployed service would observe on a user's inputs",
           "primary_policy": pc.PRIMARY, "reference_condition": pd.REFERENCE, "condition_under_test": pd.UNDER_TEST,
           "key_names": key_names(), "cpu_seconds_total": record["cpu_seconds_total"]}
    for name in DATASETS:
        d = datasets[name]
        chosen, fallback = {}, {}
        for job in record["jobs"]:
            if job["dataset"] != name:
                continue
            path = RES / job["file"]
            if sha_file(path) != job["sha256"]:
                raise SystemExit(f"{path.name} differs from the replay record")
            z = np.load(path)
            if not np.array_equal(d["eligible"], z["eligible"]):
                raise SystemExit("the eligible requests changed since the replay")
            chosen[job["condition"]] = {k: z[f"chosen_{k}"] for k in pc.LEARNERS}
            fallback[job["condition"]] = z["fallback"]
        result = pd.analyse(d, chosen, fallback, d["eligible"])
        result["completeness"] = d["completeness"]
        result["stopped_families"] = [f for f, c in d["completeness"].items() if c["stopped"]]
        result["answers_with_no_feedback_under_the_live_rule"] = {
            f: int(d["no_feedback"][d["eligible"] & (d["family"] == f)].sum()) for f in d["completeness"]}
        pd.withhold(result, result["stopped_families"])
        if name != "stream":
            result["statements"] = {}
            result["note_description_only"] = ("the rows promised on 10 November, kept as a description: no rule "
                                               "of section 8 is applied to them")
        out[name] = result
    out["cpu_seconds_analysis"] = round(cpu_seconds() - start, 1)
    write_json(RES / "results.json", out)
    print(json.dumps({"requests": out["stream"]["requests"], "stopped_families": out["stream"]["stopped_families"],
                      "statements": out["stream"]["statements"][pc.PRIMARY]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("analyse")
    r = sub.add_parser("replay")
    r.add_argument("--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2)))
    args = ap.parse_args()
    {"replay": cmd_replay, "analyse": cmd_analyse}[args.step](args)


if __name__ == "__main__":
    main()
