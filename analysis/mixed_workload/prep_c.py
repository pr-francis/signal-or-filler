"""Extract version flags, context keys and token counts before replay."""
from __future__ import annotations

import argparse
from collections import Counter
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

OUT = paths.MIXED_WORKLOAD / "prep"
WORK = paths.ARTIFACTS / "mixed_workload" / "prep"
FULL_DB = paths.ARTIFACTS / "full" / "adaptcode.db"
N_DB = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "adaptcode.db"
N_CONDITIONS = paths.DS1000 / "freeze" / "qwen-7b" / "conditions.jsonl"
B_ROSTER = paths.CONTROLS / "part_b" / "freeze" / "roster.json"
B_CONDITIONS = paths.CONTROLS / "part_b" / "freeze" / "conditions.jsonl"
U_PROMPTS = paths.ARTIFACTS / "gitchameleon" / "qwen-7b" / "prompts.jsonl"
PARSER = DEMO / "analysis" / "mixed_workload" / "version_flag.py"
FOLD_SEED, K_FOLDS = 42, 5
NUMPY_1210_TASKS = {"66", "67", "68", "70", "76", "77", "78", "79", "80"}     # outside the primary GitChameleon population


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True) + "\n")


def jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").split("\n") if x.strip()]


# requests
def ds1000() -> list[dict]:
    """DS-1000 in the order of `adaptcode.matrix.load_matrix` (library, then id), with DS-1000 origin groups."""
    from analysis.ds1000 import n_stats as st
    con = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
    rows = con.execute("SELECT problem_id, library, prompt, perturbation_origin_id FROM problems "
                       "ORDER BY library, ds1000_id").fetchall()
    con.close()
    groups = st.origin_groups([r[0] for r in rows], [r[3] for r in rows])
    design = st.Design(np.array([r[1] for r in rows], dtype=object), groups)
    return [{"id": r[0], "family": "ds1000", "text": r[2], "benchmark_library": r[1], "group": g, "fold": int(f)}
            for r, g, f in zip(rows, groups, design.fold)]


def control() -> list[dict]:
    """The 586 HumanEval and MBPP tasks with their original folds (`analyse_b.folds_of`, in roster order)."""
    from analysis.mixed_workload import analyse_b
    ids = json.loads(B_ROSTER.read_text())["task_ids"]
    with gzip.open(WORK / "tasks.jsonl.gz", "rt", encoding="utf-8") as fh:
        tasks = {t["task_id"]: t for t in map(json.loads, fh)}
    bench = [tasks[t]["benchmark"] for t in ids]
    fold = analyse_b.folds_of(bench)
    return [{"id": t, "family": "control", "text": tasks[t]["shown"], "benchmark_library": tasks[t]["benchmark"],
             "group": t, "fold": int(f)} for t, f in zip(ids, fold)]


def pinned() -> list[dict]:
    """Baseline requests for the 184 GitChameleon tasks. Folds: the 19 library groups, the largest first, each
    given to the fold that has the fewest tasks so far (ties to the lowest fold), so a whole library group
    is always held out together and the folds are close in size. No seed is involved."""
    rows = [r for r in jsonl(U_PROMPTS) if r["condition"] == "A0"]
    size = Counter(r["group_id"] for r in rows)
    order = sorted(size, key=lambda g: (-size[g], int(g.rsplit("/", 1)[1])))      # largest group first
    load, gfold = [0] * K_FOLDS, {}
    for g in order:                                   # to the fold with the fewest tasks, ties to the lowest
        f = min(range(K_FOLDS), key=lambda k: (load[k], k))
        gfold[g] = f
        load[f] += size[g]
    return [{"id": r["problem_id"], "family": "version_pinned", "text": r["messages"][-1]["content"],
             "benchmark_library": None, "group": r["group_id"], "fold": gfold[r["group_id"]],
             "primary": r["problem_id"].rsplit("/", 1)[1] not in NUMPY_1210_TASKS} for r in rows]


def requests() -> list[dict]:
    from adaptcode.l1.features import features, library_of
    from analysis.mixed_workload.version_flag import pins
    rows = ds1000() + control() + pinned()
    for r in rows:
        found = pins(r["text"])
        r["flag"] = bool(found)
        r["pinned_names"] = sorted({n for n, _v in found})
        r["cluster"] = library_of(features(r["text"]))
    return rows


# steps
def cmd_flags(_args) -> None:
    from analysis.mixed_workload.version_flag import RULE_VERSION
    rows = requests()
    out = {"rule_version": RULE_VERSION, "parser_sha256": hashlib.sha256(PARSER.read_bytes()).hexdigest(),
           "note": "a description; never used to change the parser", "families": {}}
    for family in ("ds1000", "control", "version_pinned"):
        fam = [r for r in rows if r["family"] == family]
        entry = {"requests": len(fam), "flagged": sum(r["flag"] for r in fam),
                 "pinned_names": dict(Counter(n for r in fam for n in r["pinned_names"]).most_common())}
        if family != "version_pinned":
            by = Counter(r["benchmark_library"] for r in fam)
            hit = Counter(r["benchmark_library"] for r in fam if r["flag"])
            entry["by_benchmark_library"] = {k: {"requests": by[k], "flagged": hit.get(k, 0)} for k in sorted(by)}
        out["families"][family] = entry
    write_json(OUT / "version_flag_v2.json", out)
    print(json.dumps(out, indent=1))


def cmd_keys(_args) -> None:
    rows = requests()
    out = {"fold_seed": FOLD_SEED, "folds": K_FOLDS, "families": {}}
    for family in ("ds1000", "control", "version_pinned"):
        fam = [r for r in rows if r["family"] == family]
        out["families"][family] = {
            "requests": len(fam), "groups": len({r["group"] for r in fam}),
            "fold_sizes": [sum(r["fold"] == f for r in fam) for f in range(K_FOLDS)],
            "keys": {f"{c}|{'pinned' if flag else 'not pinned'}": n
                     for (c, flag), n in sorted(Counter((r["cluster"], r["flag"]) for r in fam).items())}}
    # held-out requests whose key the training folds (all three families together) never saw
    unseen = {}
    for family in ("ds1000", "control", "version_pinned"):
        full = flag_only = total = 0
        for f in range(K_FOLDS):
            train = [r for r in rows if r["fold"] != f]
            keys = {(r["cluster"], r["flag"]) for r in train}
            flags = {r["flag"] for r in train}
            for r in rows:
                if r["family"] == family and r["fold"] == f:
                    total += 1
                    full += (r["cluster"], r["flag"]) not in keys
                    flag_only += r["flag"] not in flags
        unseen[family] = {"held_out_requests": total, "key_unseen_in_training": full,
                          "flag_value_unseen_in_training": flag_only}
    out["unseen_keys"] = unseen
    # the same count when the version-pinned family's key uses nothing but that family's own training folds
    own = Counter()
    for f in range(K_FOLDS):
        train = {(r["cluster"], r["flag"]) for r in rows if r["family"] == "version_pinned" and r["fold"] != f}
        for r in rows:
            if r["family"] == "version_pinned" and r["fold"] == f:
                own["unseen" if (r["cluster"], r["flag"]) not in train else "seen"] += 1
    out["version_pinned_key_seen_within_its_own_family"] = dict(own)
    out["version_pinned_primary_tasks"] = sum(r.get("primary", False) for r in rows if r["family"] == "version_pinned")
    write_json(OUT / "part_c_keys.json", out)
    print(json.dumps(out, indent=1))


def cmd_tokens(_args) -> None:
    out = {}
    con = sqlite3.connect(f"file:{N_DB}?mode=ro", uri=True)
    tokens_of = dict(con.execute("SELECT prompt_hash, tokens_in FROM generations WHERE sample_idx = 0"))
    con.close()
    per_arm: dict[int, list[int]] = {}
    for r in jsonl(N_CONDITIONS):
        if r["arm_id"] <= 6 and r["prompt_hash"] in tokens_of:      # problems that share a prompt share its count
            per_arm.setdefault(r["arm_id"], []).append(tokens_of[r["prompt_hash"]])
    out["ds1000_n_7b"] = {str(a): {"prompts": len(v), "mean_prompt_tokens": round(float(np.mean(v)), 1)}
                          for a, v in sorted(per_arm.items())}
    b = jsonl(B_CONDITIONS)
    out["control_part_b"] = {str(a): {"prompts": sum(r["arm_id"] == a for r in b),
                                      "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in b
                                                                                 if r["arm_id"] == a])), 1)}
                             for a in range(7)}
    u = jsonl(U_PROMPTS)
    out["version_pinned_u_7b"] = {c: {"prompts": sum(r["condition"] == c for r in u),
                                     "mean_prompt_tokens": round(float(np.mean([r["prompt_tokens"] for r in u
                                                                                if r["condition"] == c])), 1)}
                                  for c in ("A0", "D", "P")}
    write_json(OUT / "part_c_tokens.json", out)
    print(json.dumps(out, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=("flags", "keys", "tokens"))
    args = ap.parse_args()
    {"flags": cmd_flags, "keys": cmd_keys, "tokens": cmd_tokens}[args.step](args)


if __name__ == "__main__":
    main()
