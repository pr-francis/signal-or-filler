"""Count requests and record inputs for the two-family feedback comparison."""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from analysis.mixed_workload import analyse_d as ad  # noqa: E402
from analysis.mixed_workload import policy_c as pc  # noqa: E402
from analysis.mixed_workload import policy_d as pd  # noqa: E402

OUT = ad.FREEZE
FROZEN_FILES = [
    "analysis/mixed_workload/policy_d.py",
    "analysis/mixed_workload/analyse_d.py",
    "analysis/mixed_workload/freeze_d.py",
    # what part D calls or quotes, pinned so that it cannot change under it
    "analysis/mixed_workload/policy_c.py",
    "analysis/mixed_workload/analyse_c.py",
    "analysis/mixed_workload/prep_c.py",
    "analysis/mixed_workload/analyse_b.py",
    "analysis/mixed_workload/version_flag.py",
    "analysis/ds1000/analyse_n.py",
    "analysis/ds1000/n_stats.py",
    "adaptcode/sandbox/runner.py",
    "adaptcode/l1/features.py",
    "adaptcode/l1/library_rules.yaml",
    "bandits/base.py",
    "bandits/linucb.py",
]
# Stored records part D reads. Pinned by checksum here, unread.
INPUT_RECORDS = [
    "results/ds1000/freeze/qwen-7b/conditions.jsonl",
    "results/controls/part_b/freeze/roster.json",
    "results/controls/part_b/scores.jsonl",
    "results/mixed_workload/prep/part_c_keys.json",
    "results/mixed_workload/prep/version_flag_v2.json",
    "artifacts/ds1000/qwen-7b/adaptcode.db",          # N's 7B executions (not in git)
    "artifacts/full/adaptcode.db",                         # the full run's executions (not in git)
    "artifacts/mixed_workload/prep/tasks.jsonl.gz",            # the control's shown texts (not in git)
]


def stream_counts(rows: list[dict]) -> dict:
    """Label-free: families, groups, fold sizes, keys, and the held-out requests whose key no training
    request of the other four folds has (they get the pooled learner's arm)."""
    out = {"folds": pc.K_FOLDS, "requests": len(rows), "families": {}, "unseen_keys": {}}
    for family in pd.FAMILIES:
        fam = [r for r in rows if r["family"] == family]
        out["families"][family] = {
            "requests": len(fam), "share_of_stream": len(fam) / len(rows), "groups": len({r["group"] for r in fam}),
            "flagged": sum(bool(r["flag"]) for r in fam),
            "fold_sizes": [sum(r["fold"] == f for r in fam) for f in range(pc.K_FOLDS)],
            "keys": {f"{c}|{'pinned' if flag else 'not pinned'}": n
                     for (c, flag), n in sorted(Counter((r["cluster"], bool(r["flag"])) for r in fam).items())}}
        total = unseen = 0
        for f in range(pc.K_FOLDS):
            keys = {(r["cluster"], bool(r["flag"])) for r in rows if r["fold"] != f}
            held = [r for r in fam if r["fold"] == f]
            total += len(held)
            unseen += sum((r["cluster"], bool(r["flag"])) not in keys for r in held)
        out["unseen_keys"][family] = {"held_out_requests": total, "key_unseen_in_training": unseen}
    return out


def cmd_counts(_args) -> None:
    value = stream_counts(ad.requests())
    ad.write_json(OUT / "keys.json", value)
    print(json.dumps(value, indent=1))


def build_manifest(root: Path, out: Path) -> dict:
    files = {rel: ad.sha_file(root / rel) for rel in FROZEN_FILES}
    inputs = {rel: ad.sha_file(root / rel) for rel in INPUT_RECORDS}
    records = {p.name: ad.sha_file(p) for p in sorted(out.glob("*")) if p.is_file() and p.name != "freeze_manifest.json"}
    return {"experiment": "W part D", "files": files, "input_records": inputs, "records": records,
            "replays": [list(j) for j in ad.JOBS]}


def cmd_manifest(_args) -> None:
    value = build_manifest(DEMO, OUT)
    ad.write_json(OUT / "freeze_manifest.json", value)
    print(json.dumps({"files": len(value["files"]), "input_records": len(value["input_records"]),
                      "records": value["records"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    sub.add_parser("counts")
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"counts": cmd_counts, "manifest": cmd_manifest}[args.step](args)


if __name__ == "__main__":
    main()
