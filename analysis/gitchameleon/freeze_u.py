"""Prepare GitChameleon prompts and split them into batches for each checkpoint."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.gitchameleon import u_core as core  # noqa: E402

HERE = DEMO / "analysis" / "gitchameleon"
OUT = core.OUT / "freeze"
WORK = core.WORK
MODELS = ("qwen-7b", "qwen-14b")
N_MODELS = paths.MODELS
MODEL_ID = {"qwen-7b": "qwen2.5-coder-7b-instruct-awq@hf-8e8ed243bbe6+vllm-0.15.1-colab-t4",       # E's
            "qwen-14b": "qwen2.5-coder-14b-instruct-awq@hf-eb3172f06a6d+vllm-0.15.1-colab-t4"}     # N's
CONDITIONS = ("A0", "D", "P")
# E's decoding (run_20261031/config.json): greedy, 512 tokens, no text stop; the model's end-of-turn tokens stop it
PARAMS = {"temperature": 0, "top_p": 1, "max_tokens": 512, "stop": []}
WRAPPER = "u-context-v1: header and block of DS-1000 template v1 in front of E's user message"
BATCH_SIZE, BATCHES_PER_PIECE = 64, 8
ENV = {"qwen-7b": {}, "qwen-14b": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}}
# the nine tasks of E's NumPy 1.21.0 image (environment 93fa01c2...), outside U's primary population
NUMPY_1210_TASKS = ("66", "67", "68", "70", "76", "77", "78", "79", "80")


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def decode_hash() -> str:
    return core.sha_text(json.dumps({"params": PARAMS, "wrapper": WRAPPER, "extraction": "raw-on-extraction-error-v1",
                                     "unit_tokens": core.UNIT_TOKENS, "top_k": core.TOP_K}, sort_keys=True))


def prompt_hash(model_id: str, messages: list[dict]) -> str:
    return core.sha_text(model_id + "‖" + decode_hash() + "‖" + json.dumps(messages, ensure_ascii=False, sort_keys=True))


def model_pin(name: str) -> tuple[dict, object]:
    from adaptcode.config import load_config, model_identity, notebook_require
    from adaptcode.prompt import model_tokenizer
    cfg = load_config(N_MODELS / f"{name}.yaml")
    return notebook_require(model_identity(cfg)), model_tokenizer(cfg)


def private_units(name: str) -> dict[str, list[dict]]:
    text = (WORK / name).read_text(encoding="utf-8")
    return {r["task_id"]: r["units"] for r in map(json.loads, (line for line in text.split("\n") if line.strip()))}


def cmd_prompts(args) -> None:
    from adaptcode.evaluation.conversation import baseline_messages
    require, tok = model_pin(args.model)
    model_id = MODEL_ID[args.model]
    tasks = core.roster()
    retrieval = {r["task_id"]: r for r in map(json.loads, (core.OUT / "retrieval_d.jsonl").read_text().splitlines())}
    placebo = {r["task_id"]: r for r in map(json.loads, (core.OUT / "placebo_p.jsonl").read_text().splitlines())}
    real, plac = private_units("units_d.jsonl"), private_units("units_p.jsonl")

    def tokens(messages) -> int:
        return len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    rows, cmap = [], []
    for condition in CONDITIONS:
        for row in tasks:
            t = row["task_id"]
            if condition == "A0":
                units = []
            elif condition == "D":
                units = real[t]
                if [core.sha_text(u["text"]) for u in units] != [u["text_sha256"] for u in retrieval[t]["units"]]:
                    raise SystemExit(f"D {t}: the private units differ from the committed record")
            else:
                units = plac[t]
                if [core.sha_text(u["text"]) for u in units] != placebo[t]["text_sha256"]:
                    raise SystemExit(f"P {t}: the private placebo differs from the committed record")
            messages = core.context_messages(row["task"], units)
            if condition == "A0" and messages != baseline_messages(row["task"]):
                raise SystemExit(f"A0 {t}: not E's prompt")
            ph = prompt_hash(model_id, messages)
            n = tokens(messages)
            rows.append({"prompt_hash": ph, "problem_id": t, "condition": condition, "group_id": row["group_id"],
                         "environment": row["image_id"], "model_id": model_id, "decode_hash": decode_hash(),
                         "messages": messages, "params": PARAMS, "prompt_tokens": n, "require": require})
            cmap.append({"task_id": t, "condition": condition, "prompt_hash": ph, "prompt_tokens": n,
                         "group_id": row["group_id"], "environment": row["image_id"],
                         "numpy_1210_image": t.split("/")[-1] in NUMPY_1210_TASKS})
    if len({r["prompt_hash"] for r in rows}) != len(rows):
        raise SystemExit("two conditions share a prompt")
    by = {(c["task_id"], c["condition"]): c["prompt_tokens"] for c in cmap}
    diffs = [by[(row["task_id"], "D")] - by[(row["task_id"], "P")] for row in tasks]
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    (WORK / args.model).mkdir(parents=True, exist_ok=True)
    (WORK / args.model / "prompts.jsonl").write_bytes(data)
    cmap_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in cmap)
    (OUT / args.model).mkdir(parents=True, exist_ok=True)
    (OUT / args.model / "conditions.jsonl").write_text(cmap_text)
    record = {"model": args.model, "model_id": model_id, "decode_hash": decode_hash(), "params": PARAMS,
              "wrapper": WRAPPER, "require": require,
              "prompt_file": {"rows": len(rows), "sha256": sha_bytes(data),
                              "path": str((WORK / args.model / "prompts.jsonl").relative_to(DEMO))},
              "conditions_file_sha256": sha_bytes(cmap_text.encode()),
              "complete_prompt_tokens": {c: core.summary([by[(r["task_id"], c)] for r in tasks]) for c in CONDITIONS},
              "d_minus_p_complete_prompt_tokens": {"summary": core.summary(diffs),
                                                   "equal": sum(d == 0 for d in diffs),
                                                   "within_10": sum(abs(d) <= 10 for d in diffs),
                                                   "largest_absolute": max(abs(d) for d in diffs)},
              "placebo_units_same_lengths": sum(placebo[r["task_id"]]["same_lengths"] for r in tasks),
              # evaluator asked for the retrieval share of signature-only units (a header line, no documentation)
              "signature_only_d_units": sum("\n" not in u["text"].strip() for r in tasks for u in real[r["task_id"]]),
              "d_units": sum(len(real[r["task_id"]]) for r in tasks)}
    write_json(OUT / args.model / "prompts.json", record)
    print(json.dumps({k: record[k] for k in ("model", "prompt_file", "d_minus_p_complete_prompt_tokens",
                                             "placebo_units_same_lengths")}, indent=1))


def cmd_split(args) -> None:
    from analysis.common import pieces
    work = WORK / args.model
    record = json.loads((OUT / args.model / "prompts.json").read_text())
    if sha_bytes((work / "prompts.jsonl").read_bytes()) != record["prompt_file"]["sha256"]:
        raise SystemExit("the prompt file differs from its record")
    canary = paths.ARTIFACTS / "ds1000" / args.model / "canary.jsonl"     # N's canary for the same pin
    manifest = pieces.split(work / "prompts.jsonl", f"U-{args.model}", BATCH_SIZE, BATCHES_PER_PIECE,
                            ENV[args.model], "Tesla T4", canary, work / "split")
    raw = (work / "split" / "manifest.json").read_bytes()
    (OUT / args.model / "manifest.json").write_bytes(raw)
    print(json.dumps({"manifest_sha256": sha_bytes(raw), "pieces": len(manifest["pieces"]),
                      "canary_sha256": sha_bytes(canary.read_bytes())}))


FROZEN_FILES = [
    "analysis/gitchameleon/freeze_u.py",
    "analysis/gitchameleon/analyse_u.py",
    "analysis/gitchameleon/u_core.py",
    "analysis/gitchameleon/prep_u.py",
    "analysis/gitchameleon/doc_worker.py",
    "analysis/gitchameleon/environments.py",
    "configs/models/qwen-7b.yaml",
    "configs/models/qwen-14b.yaml",
    "analysis/common/pieces.py",
    "analysis/common/piece_runner.py",
    "adaptcode/evaluation/stats.py",
    "adaptcode/evaluation/gitchameleon.py",
    "adaptcode/evaluation/environments.py",
    "adaptcode/evaluation/hashing.py",
    "adaptcode/evaluation/conversation.py",
    "adaptcode/evaluation/scoring.py",
    "adaptcode/evaluation/score_worker.py",
    "adaptcode/evaluation/runner.py",
    "artifacts/gitchameleon/hidden_asset_index.json",
    "results/gitchameleon/roster.jsonl",
]


def cmd_manifest(_args) -> None:
    files = {rel: core.file_sha(DEMO / rel) for rel in FROZEN_FILES}
    mask = core.exposure_path()
    files[str(mask.relative_to(DEMO))] = core.file_sha(mask)
    models = {}
    for name in MODELS:
        rec = json.loads((OUT / name / "prompts.json").read_text())
        raw = (OUT / name / "manifest.json").read_bytes()
        manifest = json.loads(raw)
        models[name] = {"prompt_file_sha256": rec["prompt_file"]["sha256"], "prompt_rows": rec["prompt_file"]["rows"],
                        "conditions_sha256": core.file_sha(OUT / name / "conditions.jsonl"),
                        "split_manifest_sha256": sha_bytes(raw), "pin_sha256": manifest["pin_sha256"],
                        "canary_sha256": manifest["canary"]["sha256"], "pieces": len(manifest["pieces"])}
    prep = {p.name: core.file_sha(p) for p in sorted(core.OUT.glob("*")) if p.is_file()}
    write_json(OUT / "freeze_manifest.json", {"experiment": "U", "files": files, "prep_records": prep, "models": models})
    print(json.dumps(models, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("prompts", "split"):
        s = sub.add_parser(name)
        s.add_argument("model", choices=MODELS)
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"prompts": cmd_prompts, "split": cmd_split, "manifest": cmd_manifest}[args.step](args)


if __name__ == "__main__":
    main()
