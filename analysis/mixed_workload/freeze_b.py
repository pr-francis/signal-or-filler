"""Prepare the seven control conditions for each HumanEval and MBPP task."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.mixed_workload import contract_b  # noqa: E402

HERE = DEMO / "analysis" / "mixed_workload"
PREP = paths.CONTROLS / "prep"
PREP_WORK = paths.ARTIFACTS / "mixed_workload" / "prep"
OUT = paths.CONTROLS / "part_b" / "freeze"
WORK = paths.ARTIFACTS / "mixed_workload" / "part_b"
N7B_CANARY = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "canary.jsonl"
MODEL_FILE = paths.MODELS / "qwen-7b.yaml"

# arm ids as everywhere in the project: 0 none, then (source, k)
ARMS = {0: (None, 0), 1: ("docs", 1), 2: ("docs", 5), 3: ("stackoverflow", 1), 4: ("stackoverflow", 5),
        5: ("github", 1), 6: ("github", 5)}
SOURCES = ("docs", "stackoverflow", "github")
BATCH_SIZE, BATCHES_PER_PIECE = 64, 8
EXPECTED_TASKS = 586


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def read_gz(path: Path) -> list[dict]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.read().split("\n") if line]


def write_rows(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return sha_bytes(text.encode("utf-8"))


def task_order(task_id: str):
    bench, n = task_id.split("/")
    return bench, int(n)


# roster
def roster(tasks: list[dict], flagged: list[str]) -> list[dict]:
    """The control tasks in a fixed order, without the tasks the leakage audit flagged."""
    known = {t["task_id"] for t in tasks}
    missing = sorted(set(flagged) - known)
    if missing:
        raise SystemExit(f"flagged tasks that are not in the task list: {missing}")
    return sorted((t for t in tasks if t["task_id"] not in set(flagged)), key=lambda t: task_order(t["task_id"]))


def cmd_roster(_args) -> None:
    public = json.loads((PREP / "tasks.json").read_text())
    leak = json.loads((PREP / "leakage.json").read_text())
    kept = roster(public["tasks"], leak["flagged_top1"])
    if len(kept) != EXPECTED_TASKS:
        raise SystemExit(f"{len(kept)} tasks, expected {EXPECTED_TASKS}")
    counts = {}
    for t in kept:
        counts[t["benchmark"]] = counts.get(t["benchmark"], 0) + 1
    write_json(OUT / "roster.json", {
        "rule": "the 591 control tasks of the preparation minus the tasks whose top unit of any source holds "
                "0.5 or more of the reference solution's token 3-grams (leakage.json, flagged_top1)",
        "excluded": sorted(leak["flagged_top1"], key=task_order), "counts": counts, "tasks": len(kept),
        "inputs": {"tasks.json": sha_file(PREP / "tasks.json"), "leakage.json": sha_file(PREP / "leakage.json")},
        "task_ids": [t["task_id"] for t in kept],
        "shown_sha256": {t["task_id"]: t["shown_sha256"] for t in kept}})
    print(json.dumps({"tasks": len(kept), "counts": counts, "excluded": sorted(leak["flagged_top1"], key=task_order)}))


# prompts
def load_units() -> dict[str, dict[str, list[dict]]]:
    """The private unit texts, checked unit by unit against the committed retrieval record."""
    from analysis.ds1000 import n_core as core
    public = {}
    for line in (PREP / "retrieval.jsonl").read_text().split("\n"):
        if line:
            r = json.loads(line)
            public[r["task_id"]] = r
    out: dict[str, dict[str, list[dict]]] = {}
    for source in SOURCES:
        for row in read_gz(PREP_WORK / f"units_{source}.jsonl.gz"):
            expected = [u["text_sha256"] for u in public[row["task_id"]]["sources"][source]["units"]]
            if [core.sha_text(u["text"]) for u in row["units"]] != expected:
                raise SystemExit(f"{row['task_id']} {source}: the private units differ from the committed record")
            out.setdefault(row["task_id"], {})[source] = row["units"]
    return out


def cmd_prompts(_args) -> None:
    from adaptcode.config import decode_hash, decode_params, load_config, model_identity, notebook_require, prompt_hash
    from adaptcode.prompt import full_prompt_text, model_tokenizer, truncate_snippets
    from analysis.ds1000 import n_core as core

    if (WORK / "prompts.jsonl").exists():
        raise SystemExit("part B's prompts are built once")
    cfg = load_config(MODEL_FILE)
    model, tok, params = model_identity(cfg), model_tokenizer(cfg), decode_params(cfg)
    limits = cfg["pipeline"]["truncation"]
    # the decode hash names this part's own contract and extraction rule, so a control prompt can never
    # share a hash with a DS-1000 prompt of the same text
    dh = "w-b-" + sha_bytes(json.dumps({"decode": params, "contract": contract_b.CONTRACT,
                                        "system_sha256": sha_bytes(contract_b.SYSTEM.encode()),
                                        "truncation": limits, "base": decode_hash(cfg)}, sort_keys=True).encode())[:24]
    require = notebook_require(model)
    record = json.loads((OUT / "roster.json").read_text())
    shown = {t["task_id"]: t["shown"] for t in read_gz(PREP_WORK / "tasks.jsonl.gz")}
    units = load_units()
    rows, cmap, seen = [], [], set()
    for tid in record["task_ids"]:
        if core.sha_text(shown[tid]) != record["shown_sha256"][tid]:
            raise SystemExit(f"{tid}: the shown text differs from the committed task record")
        for arm, (source, k) in ARMS.items():
            chosen = units[tid][source][:k] if source else []
            if source and len(chosen) != k:
                raise SystemExit(f"{tid} arm {arm}: {len(chosen)} units, expected {k}")
            kept, ctx = truncate_snippets(chosen, tok, limits["snippet"], limits["context"]) if chosen else ([], 0)
            messages = contract_b.messages(shown[tid], kept)
            ph = prompt_hash(model["model_id"], dh, full_prompt_text(messages))
            if ph in seen:
                raise SystemExit(f"{tid} arm {arm}: a repeated prompt; every cell must have its own prompt")
            seen.add(ph)
            n_tok = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            cmap.append({"task_id": tid, "arm_id": arm, "prompt_hash": ph, "units": len(kept),
                         "context_tokens": ctx, "prompt_tokens": n_tok})
            rows.append({"prompt_hash": ph, "problem_id": tid, "arm_id": arm, "model_id": model["model_id"],
                         "decode_hash": dh, "messages": messages, "params": params, "prompt_tokens": n_tok,
                         "require": require})
    sha = write_rows(WORK / "prompts.jsonl", rows)
    cmap_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in cmap)
    (OUT / "conditions.jsonl").write_text(cmap_text)
    by_arm = {}
    for r in cmap:
        by_arm.setdefault(r["arm_id"], []).append(r["prompt_tokens"])
    tokens = {str(a): {"total": sum(v), "mean": round(sum(v) / len(v), 1), "median": sorted(v)[len(v) // 2],
                       "max": max(v)} for a, v in sorted(by_arm.items())}
    out = {"model_id": model["model_id"], "provider_version": model["provider_version"], "decode_hash": dh,
           "decode": params, "contract": contract_b.CONTRACT, "system_sha256": sha_bytes(contract_b.SYSTEM.encode()),
           "require": require, "prompts": {"rows": len(rows), "sha256": sha, "cells": len(cmap)},
           "conditions_file_sha256": sha_bytes(cmap_text.encode()), "prompt_tokens_by_arm": tokens,
           "prompt_tokens_total": sum(r["prompt_tokens"] for r in cmap),
           "arms": {str(a): {"source": s or "none", "k": k} for a, (s, k) in ARMS.items()},
           "inputs": {"roster.json": sha_file(OUT / "roster.json"), "retrieval.jsonl": sha_file(PREP / "retrieval.jsonl"),
                      "tasks_file_sha256": json.loads((PREP / "tasks.json").read_text())["tasks_file_sha256"]}}
    write_json(OUT / "prompts.json", out)
    print(json.dumps({k: out[k] for k in ("prompts", "decode_hash", "prompt_tokens_total", "prompt_tokens_by_arm")}, indent=1))


def cmd_split(_args) -> None:
    from analysis.common import pieces
    record = json.loads((OUT / "prompts.json").read_text())
    if sha_file(WORK / "prompts.jsonl") != record["prompts"]["sha256"]:
        raise SystemExit("prompts.jsonl differs from its record")
    manifest = pieces.split(WORK / "prompts.jsonl", "W-B-qwen-7b", BATCH_SIZE, BATCHES_PER_PIECE, {}, "Tesla T4",
                            N7B_CANARY, WORK / "split")
    raw = (WORK / "split" / "manifest.json").read_bytes()
    (OUT / "manifest_answers.json").write_bytes(raw)
    print(json.dumps({"manifest_sha256": sha_bytes(raw), "pieces": len(manifest["pieces"]),
                      "pin_sha256": manifest["pin_sha256"], "canary_sha256": sha_file(N7B_CANARY)}, indent=1))


FROZEN_FILES = [
    "analysis/mixed_workload/freeze_b.py",
    "analysis/mixed_workload/analyse_b.py",
    "analysis/mixed_workload/contract_b.py",
    "configs/models/qwen-7b.yaml",
    "analysis/common/pieces.py",
    "analysis/common/piece_runner.py",
    "adaptcode/prompt.py",
    "adaptcode/config.py",
]


def cmd_manifest(_args) -> None:
    files = {rel: sha_file(DEMO / rel) for rel in FROZEN_FILES}
    records = {p.name: sha_file(p) for p in sorted(OUT.glob("*")) if p.is_file() and p.name != "freeze_manifest.json"}
    write_json(OUT / "freeze_manifest.json", {"experiment": "W part B", "files": files, "records": records})
    print(json.dumps(records, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("roster", "prompts", "split", "manifest"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"roster": cmd_roster, "prompts": cmd_prompts, "split": cmd_split, "manifest": cmd_manifest}[args.step](args)


if __name__ == "__main__":
    main()
