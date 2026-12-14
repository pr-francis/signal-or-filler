"""Compare each retrieval arm with no retrieval on HumanEval and MBPP."""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.mixed_workload import contract_b  # noqa: E402
from analysis.mixed_workload import freeze_b as fb  # noqa: E402

RES = paths.CONTROLS / "part_b"
MERGED = fb.WORK / "generations.jsonl"
SANDBOX_IMAGE = "adaptcode/ds1000-env:v2"
SANDBOX_IMAGE_ID = "sha256:67237916399dfcc0dbcdd1285b0bf14cdcac1cdd1bcac97903e0966327983437"
TIMEOUT_S, SLOTS, ATTEMPTS = 60, 2, 3
SEED, REPS, FOLD_SEED, K_FOLDS = 20261026, 10_000, 42, 5
RETRIEVAL_ARMS = (1, 2, 3, 4, 5, 6)
MIN_COMPLETE = 0.98
DOCKER = ["docker", "run", "--rm", "-i", "--network", "none", "--cpus", "1", "--memory", "2g", "--memory-swap", "2g",
          "--pids-limit", "256", "--read-only", "--tmpfs", "/tmp:rw,exec,size=512m", "--user", "10001:10001",
          "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--entrypoint", "timeout"]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, default=float) + "\n")


def sha_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# score
def classify(exit_code: int) -> str:
    """The verdict of one sandbox run. 124 is `timeout`'s own exit; 137 a kill for memory; 125 to 127 mean
    the container itself did not run, which is an infrastructure failure and never a model failure."""
    if exit_code == 0:
        return "pass"
    if exit_code == 124:
        return "timeout"
    if exit_code == 137:
        return "out_of_memory"
    if exit_code in (125, 126, 127):
        return "infrastructure"
    return "fail"


def run_program(program: str) -> dict:
    last = {}
    for attempt in range(1, ATTEMPTS + 1):
        t0 = time.monotonic()
        r = subprocess.run(DOCKER + [SANDBOX_IMAGE_ID, str(TIMEOUT_S), "python", "-"], input=program,
                           capture_output=True, text=True)
        verdict = classify(r.returncode)
        tail = (r.stderr.strip().split("\n") or [""])[-1][:200]
        last = {"exit": r.returncode, "class": verdict, "seconds": round(time.monotonic() - t0, 2),
                "error": "" if verdict == "pass" else tail.split(":")[0][:80], "attempts": attempt}
        if verdict != "infrastructure":
            break
    return last


def committed_merge() -> dict:
    record = RES / "run" / "merged.json"
    if not record.exists():
        raise SystemExit(f"{record} is missing: commit the merge record before any answer is scored")
    value = json.loads(record.read_text())
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", str(record)], cwd=DEMO, capture_output=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", str(record)], cwd=DEMO, capture_output=True, text=True)
    if tracked.returncode != 0 or dirty.stdout.strip():
        raise SystemExit("the merge record is not committed")
    if hashlib.sha256(MERGED.read_bytes()).hexdigest() != value["merged_sha256"]:
        raise SystemExit("the merged answers differ from the committed merge record")
    return value


def cmd_score(_args) -> None:
    committed_merge()
    image_id = subprocess.run(["docker", "image", "inspect", SANDBOX_IMAGE, "--format", "{{.Id}}"], check=True,
                              capture_output=True, text=True).stdout.strip()
    if image_id != SANDBOX_IMAGE_ID:
        raise SystemExit(f"the sandbox image is {image_id}, not the pinned {SANDBOX_IMAGE_ID}")
    answers = {}
    for line in MERGED.read_text(encoding="utf-8").split("\n"):
        if line:
            d = json.loads(line)
            answers[d["prompt_hash"]] = d
    with gzip.open(fb.PREP_WORK / "tasks.jsonl.gz", "rt", encoding="utf-8") as fh:
        tests = {t["task_id"]: t["test"] for t in map(json.loads, (x for x in fh.read().split("\n") if x))}
    cells = [json.loads(x) for x in (fb.OUT / "conditions.jsonl").read_text().split("\n") if x]
    programs, rows = {}, []
    for c in cells:
        a = answers[c["prompt_hash"]]
        module = contract_b.extract(a["raw_response"])
        program = contract_b.program(module, tests[c["task_id"]])
        key = sha_text(program)
        programs[key] = program
        rows.append({"task_id": c["task_id"], "arm_id": c["arm_id"], "prompt_hash": c["prompt_hash"],
                     "module_sha256": sha_text(module), "program_sha256": key, "tokens_out": a["tokens_out"],
                     "finish_reason": a["finish_reason"], "prompt_tokens": c["prompt_tokens"]})
    started = time.monotonic()
    keys = sorted(programs)
    with ThreadPoolExecutor(SLOTS) as pool:
        results = dict(zip(keys, pool.map(lambda k: run_program(programs[k]), keys)))
    for r in rows:
        r.update(results[r["program_sha256"]])
    RES.mkdir(parents=True, exist_ok=True)
    (RES / "scores.jsonl").write_text("".join(json.dumps(r, sort_keys=True) + "\n" for r in rows))
    classes = {}
    for r in rows:
        classes[r["class"]] = classes.get(r["class"], 0) + 1
    summary = {"cells": len(rows), "distinct_programs": len(keys), "classes": classes, "image_id": image_id,
               "seconds": round(time.monotonic() - started, 1), "timeout_s": TIMEOUT_S, "slots": SLOTS,
               "answers_at_token_limit": sum(r["finish_reason"] == "length" for r in rows)}
    write_json(RES / "run" / "scoring.json", summary)
    print(json.dumps(summary, indent=1))


# analyse
def mcnemar_exact(fixes: int, breaks: int) -> float:
    """Two-sided exact McNemar test: the binomial test on the pairs that changed."""
    from scipy.stats import binomtest
    n = fixes + breaks
    return 1.0 if n == 0 else float(binomtest(fixes, n, 0.5).pvalue)


def holm(ps: list[float]) -> list[float]:
    order, out, run = np.argsort(ps), [0.0] * len(ps), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(ps) - r) * ps[i]))
        out[i] = run
    return out


def contrast(a: np.ndarray, b: np.ndarray, rng_seed: int = SEED) -> dict:
    """a minus b over tasks (NaN where a verdict is missing): the difference in points, a task bootstrap
    interval and the exact McNemar test. `fixes` are tasks a passes and b fails."""
    ok = ~np.isnan(a) & ~np.isnan(b)
    a, b = a[ok], b[ok]
    n = len(a)
    d = a - b
    rng = np.random.default_rng(rng_seed)
    boot = d[rng.integers(0, n, size=(REPS, n))].mean(axis=1)
    fixes, breaks = int(((a == 1) & (b == 0)).sum()), int(((a == 0) & (b == 1)).sum())
    return {"n": n, "missing": int((~ok).sum()), "a_rate": float(a.mean()), "b_rate": float(b.mean()),
            "diff_pp": float(100 * d.mean()),
            "ci_pp": [float(100 * np.percentile(boot, 2.5)), float(100 * np.percentile(boot, 97.5))],
            "fixes": fixes, "breaks": breaks, "p_mcnemar": mcnemar_exact(fixes, breaks),
            "harm_rate": float(breaks / (b == 1).sum()) if (b == 1).any() else None,
            "help_rate": float(fixes / (b == 0).sum()) if (b == 0).any() else None}


def statement(c: dict) -> str:
    """Classify the effect by its interval and adjusted probability."""
    lo, hi = c["ci_pp"]
    if c["holm"] < 0.05 and hi < 0:
        return "worse than no retrieval on the control"
    if c["holm"] < 0.05 and lo > 0:
        return "better than no retrieval on the control"
    return "no demonstrated difference from no retrieval"


def folds_of(benchmarks: list[str]) -> np.ndarray:
    """Five folds by task: the tasks of each benchmark shuffled with the fold seed and dealt in turn."""
    rng = np.random.default_rng(FOLD_SEED)
    fold, offset = np.empty(len(benchmarks), dtype=int), 0
    for bench in sorted(set(benchmarks)):
        idx = np.flatnonzero(np.array(benchmarks) == bench)
        for j, i in enumerate(idx[rng.permutation(len(idx))]):
            fold[i] = (offset + j) % K_FOLDS
        offset += len(idx)
    return fold


def cross_fitted(R: np.ndarray, fold: np.ndarray, arms: tuple[int, ...]) -> tuple[np.ndarray, list[int]]:
    """Each task gets the verdict of the arm that is best on the other folds (ties to the lower arm id)."""
    out, chosen = np.empty(R.shape[0]), []
    for f in range(K_FOLDS):
        train = fold != f
        rates = [R[train, a].mean() for a in arms]
        best = arms[int(np.argmax(rates))]
        chosen.append(best)
        out[fold == f] = R[fold == f, best]
    return out, chosen


def matrix(rows: list[dict], task_ids: list[str]) -> tuple[np.ndarray, np.ndarray]:
    index = {t: i for i, t in enumerate(task_ids)}
    R = np.full((len(task_ids), 7), np.nan)
    T = np.zeros((len(task_ids), 7))
    for r in rows:
        if r["class"] != "infrastructure":
            R[index[r["task_id"]], r["arm_id"]] = float(r["class"] == "pass")
        T[index[r["task_id"]], r["arm_id"]] = r["prompt_tokens"]
    return R, T


def analyse(rows: list[dict], task_ids: list[str], benchmarks: list[str]) -> dict:
    R, T = matrix(rows, task_ids)
    complete = ~np.isnan(R).any(axis=1)
    out = {"tasks": len(task_ids), "complete_tasks": int(complete.sum()),
           "incomplete": [t for t, ok in zip(task_ids, complete) if not ok]}
    if complete.mean() < MIN_COMPLETE:
        out["stopped"] = f"fewer than {MIN_COMPLETE:.0%} of the tasks have all seven verdicts"
        return out
    Rc, Tc = R[complete], T[complete]
    bench = [b for b, ok in zip(benchmarks, complete) if ok]
    out["pass_rates"] = {str(a): float(Rc[:, a].mean()) for a in range(7)}
    out["pass_rates_by_benchmark"] = {b: {str(a): float(Rc[np.array(bench) == b, a].mean()) for a in range(7)}
                                      for b in sorted(set(bench))}
    out["prompt_tokens_mean"] = {str(a): float(Tc[:, a].mean()) for a in range(7)}
    primary = {str(a): contrast(Rc[:, a], Rc[:, 0]) for a in RETRIEVAL_ARMS}
    for a, h in zip(RETRIEVAL_ARMS, holm([primary[str(a)]["p_mcnemar"] for a in RETRIEVAL_ARMS])):
        primary[str(a)]["holm"] = h
        primary[str(a)]["statement"] = statement(primary[str(a)])
    out["primary_arm_minus_no_retrieval"] = primary
    out["by_benchmark"] = {b: {str(a): contrast(Rc[np.array(bench) == b, a], Rc[np.array(bench) == b, 0])
                               for a in RETRIEVAL_ARMS} for b in sorted(set(bench))}
    fold = folds_of(bench)
    best_all, chosen_all = cross_fitted(Rc, fold, tuple(range(7)))
    best_ret, chosen_ret = cross_fitted(Rc, fold, RETRIEVAL_ARMS)
    mean_ret = Rc[:, 1:].mean(axis=1)
    out["secondary"] = {
        "best_fixed_in_sample": int(np.argmax(Rc.mean(axis=0))),
        "best_fixed_cross_fitted": {"pass_rate": float(best_all.mean()), "arm_by_fold": chosen_all},
        "best_retrieval_arm_cross_fitted": {"pass_rate": float(best_ret.mean()), "arm_by_fold": chosen_ret,
                                            "minus_no_retrieval": contrast(best_ret, Rc[:, 0])},
        "mean_of_retrieval_arms_minus_no_retrieval": contrast(mean_ret, Rc[:, 0]) | {"fixes": None, "breaks": None,
                                                                                    "p_mcnemar": None,
                                                                                    "harm_rate": None, "help_rate": None},
        "oracle": float(Rc.max(axis=1).mean()),
        "same_verdict_on_every_arm": int((Rc.min(axis=1) == Rc.max(axis=1)).sum()),
    }
    return out


def cmd_analyse(_args) -> None:
    rows = [json.loads(x) for x in (RES / "scores.jsonl").read_text().split("\n") if x]
    roster = json.loads((fb.OUT / "roster.json").read_text())
    task_ids = roster["task_ids"]
    benchmarks = ["humaneval" if t.startswith("HumanEval/") else "mbpp" for t in task_ids]
    out = analyse(rows, task_ids, benchmarks)
    out["answers_at_token_limit"] = sum(r["finish_reason"] == "length" for r in rows)
    out["classes_by_arm"] = {}
    for r in rows:
        c = out["classes_by_arm"].setdefault(str(r["arm_id"]), {})
        c[r["class"]] = c.get(r["class"], 0) + 1
    write_json(RES / "results.json", out)
    print(json.dumps({k: out.get(k) for k in ("tasks", "complete_tasks", "pass_rates", "stopped")}, indent=1))
    for a, c in out.get("primary_arm_minus_no_retrieval", {}).items():
        print(a, f"{c['diff_pp']:+.2f}", [round(x, 2) for x in c["ci_pp"]], f"holm {c['holm']:.3f}", c["statement"])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("score", "analyse"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"score": cmd_score, "analyse": cmd_analyse}[args.step](args)


if __name__ == "__main__":
    main()
