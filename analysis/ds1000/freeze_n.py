"""Prepare model-specific DS-1000 prompts, condition maps and generation batches."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sqlite3
import sys

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.ds1000 import n_core as core  # noqa: E402

HERE = DEMO / "analysis" / "ds1000"
OUT = core.OUT / "freeze"
MODELS = ("qwen-7b", "qwen-1.5b", "qwen-14b")
FULL_DB = paths.ARTIFACTS / "full" / "adaptcode.db"

# Arm IDs in each model database
REAL = {1: ("docs", 1), 2: ("docs", 5), 3: ("stackoverflow", 1), 4: ("stackoverflow", 5),
        5: ("github", 1), 6: ("github", 5)}
PLACEBO_ARM = {a: 20 + a for a in REAL}            # P1..P6 = arm ids 21..26
GD_ARM, GP_ARM, A0_ARM = 31, 32, 0
CONDITIONS = {"qwen-7b": ["A0", "R1", "R2", "R3", "R4", "R5", "R6", "P1", "P2", "P3", "P4", "P5", "P6", "GD", "GP"],
              "qwen-1.5b": ["A0", "R1", "R2", "R3", "R4", "R5", "R6", "P1", "P2", "P3", "P4", "P5", "P6", "GD", "GP"],
              "qwen-14b": ["A0", "R2", "R4", "R6", "P2", "P4", "P6", "GD", "GP"]}
ARM_OF = {"A0": A0_ARM, "GD": GD_ARM, "GP": GP_ARM, **{f"R{a}": a for a in REAL},
          **{f"P{a}": PLACEBO_ARM[a] for a in REAL}}
ARM_ROWS = [(A0_ARM, "none", 0)] + [(a, s, k) for a, (s, k) in REAL.items()] + \
           [(PLACEBO_ARM[a], f"placebo_{s}", k) for a, (s, k) in REAL.items()] + \
           [(GD_ARM, "correct_docs_passages", 5), (GP_ARM, "placebo_correct_docs", 5)]

# Generation batches
BATCH_SIZE, BATCHES_PER_PIECE = 64, 8
ENV = {"qwen-7b": {}, "qwen-1.5b": {}, "qwen-14b": {"PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True"}}

# Inputs from prep_n.py
INPUTS = ["retrieval_v2.jsonl", "placebo.jsonl", "bound.jsonl"]


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def config(name: str) -> dict:
    from adaptcode.config import load_config
    if name not in MODELS:
        raise SystemExit(f"model must be one of {MODELS}")
    cfg = load_config(paths.MODELS / f"{name}.yaml")
    override = cfg["model"]["load"].get("num_gpu_blocks_override")
    if override is not None and not isinstance(override, int):
        raise SystemExit(f"{name}: the fixed cache size is not set yet ({override!r})")
    return cfg


def folder(name: str) -> Path:
    return core.WORK / name


def write_rows(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return sha_bytes(data)


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


# canary
def cmd_canary(args) -> None:
    """The one-unit and five-unit made-up prompts of the first eight tasks of the serving check (16 rows),
    with the model's pin.
    `--measure` drops the fixed cache size from the rows, to read the size the engine chooses itself."""
    from adaptcode.config import decode_hash, decode_params, model_identity, notebook_require, prompt_hash
    from adaptcode.config import load_config
    from adaptcode.prompt import full_prompt_text, model_tokenizer
    from analysis.ds1000 import serving_check

    cfg = load_config(paths.MODELS / f"{args.model}.yaml")
    model = model_identity(cfg)
    if args.measure:
        model["load"].pop("num_gpu_blocks_override", None)
    elif not isinstance(model["load"].get("num_gpu_blocks_override"), int):
        raise SystemExit("the fixed cache size is not set yet; build the --measure canary first")
    tok, dh, params = model_tokenizer(cfg), decode_hash(cfg), decode_params(cfg)
    rows = [{"prompt_hash": prompt_hash(model["model_id"], dh, full_prompt_text(m)), "problem_id": label,
             "group": group, "arm_id": serving_check.CHECK_ARM, "model_id": model["model_id"], "decode_hash": dh,
             "messages": m, "params": params,
             "prompt_tokens": len(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True)),
             "require": notebook_require(model)}
            for label, group, m in serving_check.build(cfg) if group in ("one unit", "five units")][:16]
    # the first eight made-up tasks, as in the rehearsal's canary (its 14B file had sha256 ef8673eb...)
    if len(rows) != 16:
        raise SystemExit(f"expected 16 canary prompts, built {len(rows)}")
    name = "canary_measure.jsonl" if args.measure else "canary.jsonl"
    sha = write_rows(folder(args.model) / name, rows)
    print(json.dumps({"file": str(folder(args.model) / name), "sha256": sha, "rows": len(rows),
                      "load": rows[0]["require"]["load"]}, indent=1))


# prompts
def check_inputs() -> dict:
    """The public records of prep_n.py must be the committed ones, and the private unit files must
    agree with them unit by unit (checked below by text checksum)."""
    return {name: sha_file(core.OUT / name) for name in INPUTS}


def load_private(name: str) -> dict[str, list[dict]]:
    with gzip.open(core.WORK / f"{name}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return {row["problem_id"]: row.get("units") or [] for row in map(json.loads, stream)}


def condition_units(qs: list[dict]) -> dict[str, dict[str, list[dict]]]:
    """For every condition, the units each problem shows (an empty list is the no-retrieval prompt).
    Every unit's text is checked against the checksum in the committed public record."""
    public = {r["problem_id"]: r for r in map(json.loads, (core.OUT / "retrieval_v2.jsonl").read_text().splitlines())}
    placebo_public = {r["problem_id"]: r for r in map(json.loads, (core.OUT / "placebo.jsonl").read_text().splitlines())}
    bound_public = {r["problem_id"]: r for r in map(json.loads, (core.OUT / "bound.jsonl").read_text().splitlines())}
    out: dict[str, dict[str, list[dict]]] = {"A0": {q["problem_id"]: [] for q in qs}}
    for source in core.SOURCES:
        units = load_private(f"units_{source}")
        for arm, (s, k) in REAL.items():
            if s != source:
                continue
            out[f"R{arm}"] = {}
            for q in qs:
                p = q["problem_id"]
                chosen = units[p][:k]
                expected = [u["text_sha256"] for u in public[p]["sources"][source]["units"][:k]]
                if [core.sha_text(u["text"]) for u in chosen] != expected:
                    raise SystemExit(f"R{arm} {p}: the private units differ from the committed record")
                out[f"R{arm}"][p] = chosen
    for arm in REAL:
        placebo = load_private(f"placebo_arm{arm}")
        out[f"P{arm}"] = {}
        for q in qs:
            p = q["problem_id"]
            expected = placebo_public[p]["arms"][str(arm)]["text_sha256"]
            if [core.sha_text(u["text"]) for u in placebo[p]] != expected:
                raise SystemExit(f"P{arm} {p}: the private placebo differs from the committed record")
            out[f"P{arm}"][p] = placebo[p]
    gd, gp = load_private("units_gd"), load_private("placebo_gp")
    out["GD"], out["GP"] = {}, {}
    for p, record in bound_public.items():
        if [core.sha_text(u["text"]) for u in gd[p]] != [u["text_sha256"] for u in record["units"]]:
            raise SystemExit(f"GD {p}: the private units differ from the committed record")
        out["GD"][p] = gd[p]
        out["GP"][p] = gp[p]
    return out


def make_database(path: Path, cfg: dict) -> sqlite3.Connection:
    """A new database for the model: the problems without their reference code, the model-specific arms."""
    from adaptcode.db import connect
    from adaptcode.pipeline import init_db
    if path.exists():
        raise SystemExit(f"{path} exists; the prompts of a model are built once, into a new database")
    con = connect(path)
    init_db(con, cfg)
    full = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
    rows = full.execute("SELECT problem_id, ds1000_id, library, prompt, test_code, perturbation_origin_id, "
                        "perturbation_type, meta_json FROM problems ORDER BY problem_id").fetchall()
    full.close()
    con.executemany("INSERT INTO problems(problem_id, ds1000_id, library, prompt, test_code, reference_code, "
                    "perturbation_origin_id, perturbation_type, meta_json) VALUES (?,?,?,?,?,NULL,?,?,?)", rows)
    con.executemany("INSERT OR IGNORE INTO arms(arm_id, source, top_k, is_bandit_arm) VALUES (?,?,?,0)", ARM_ROWS)
    con.execute("UPDATE arms SET is_bandit_arm = CASE WHEN arm_id BETWEEN 0 AND 6 THEN 1 ELSE 0 END")
    con.commit()
    return con


def cmd_prompts(args) -> None:
    from adaptcode.config import decode_hash, decode_params, model_identity, notebook_require, prompt_hash
    from adaptcode.db import add_condition
    from adaptcode.prompt import build_messages, full_prompt_text, model_tokenizer, truncate_snippets
    from analysis.ds1000.prep_n import questions

    cfg = config(args.model)
    model, tok, dh, params = model_identity(cfg), model_tokenizer(cfg), decode_hash(cfg), decode_params(cfg)
    limits = cfg["pipeline"]["truncation"]
    require = notebook_require(model)
    inputs = check_inputs()
    qs = questions()
    units = condition_units(qs)
    work = folder(args.model)
    con = make_database(work / "adaptcode.db", cfg)
    prompt_of = {q["problem_id"]: q["prompt"] for q in qs}
    rows, seen, cmap = [], {}, []
    for condition in CONDITIONS[args.model]:
        arm = ARM_OF[condition]
        for p in sorted(units[condition]):
            shown = units[condition][p]
            kept, ctx = truncate_snippets(shown, tok, limits["snippet"], limits["context"]) if shown else ([], 0)
            if [u["text"] for u in kept] != [u["text"] for u in shown]:
                raise SystemExit(f"{condition} {p}: a unit would be cut again by this model's tokenizer")
            messages = build_messages(prompt_of[p], kept)
            ph = prompt_hash(model["model_id"], dh, full_prompt_text(messages))
            add_condition(con, p, arm, model["model_id"], dh, 0, ph)
            cmap.append({"problem_id": p, "condition": condition, "arm_id": arm, "prompt_hash": ph,
                         "units": len(kept)})
            if ph in seen:
                continue
            n_tok = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            seen[ph] = (p, arm)
            con.execute("INSERT INTO prompts VALUES (?,?,?,?,?,?,?,?)",
                        (ph, p, arm, model["model_id"], dh, json.dumps(messages), n_tok, ctx))
            rows.append({"prompt_hash": ph, "problem_id": p, "arm_id": arm, "model_id": model["model_id"],
                         "decode_hash": dh, "messages": messages, "params": params, "prompt_tokens": n_tok,
                         "require": require})
    con.commit()
    con.close()
    sha = write_rows(work / "prompts.jsonl", rows)
    cmap_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in cmap)
    (OUT / args.model).mkdir(parents=True, exist_ok=True)
    (OUT / args.model / "conditions.jsonl").write_text(cmap_text)
    by_condition = {}
    first = {}
    for r in cmap:
        c = by_condition.setdefault(r["condition"], {"problems": 0, "with_units": 0, "own_prompt": 0,
                                                     "prompt_shared_with": {}})
        c["problems"] += 1
        c["with_units"] += r["units"] > 0
        owner = first.setdefault(r["prompt_hash"], r["condition"])
        if owner == r["condition"]:
            c["own_prompt"] += 1
        else:
            c["prompt_shared_with"][owner] = c["prompt_shared_with"].get(owner, 0) + 1
    tokens = sorted(r["prompt_tokens"] for r in rows)
    record = {"model": args.model, "model_id": model["model_id"], "provider_version": model["provider_version"],
              "decode_hash": dh, "require": require, "inputs_sha256": inputs,
              "prompt_file": {"rows": len(rows), "sha256": sha, "path": str((work / "prompts.jsonl").relative_to(DEMO))},
              "conditions_file_sha256": sha_bytes(cmap_text.encode()), "conditions": by_condition,
              "cells": len(cmap), "prompt_tokens": {"total": sum(tokens), "median": tokens[len(tokens) // 2],
                                                     "max": tokens[-1]}}
    write_json(OUT / args.model / "prompts.json", record)
    print(json.dumps({k: record[k] for k in ("model", "cells", "prompt_file", "prompt_tokens")}, indent=1))


# split
def cmd_split(args) -> None:
    from analysis.common import pieces
    work = folder(args.model)
    record = json.loads((OUT / args.model / "prompts.json").read_text())
    if sha_file(work / "prompts.jsonl") != record["prompt_file"]["sha256"]:
        raise SystemExit("the prompt file differs from its record")
    canary = work / "canary.jsonl"
    manifest = pieces.split(work / "prompts.jsonl", f"N-{args.model}", BATCH_SIZE, BATCHES_PER_PIECE,
                            ENV[args.model], "Tesla T4", canary, work / "split")
    raw = (work / "split" / "manifest.json").read_bytes()
    (OUT / args.model / "manifest.json").write_bytes(raw)
    print(json.dumps({"manifest_sha256": sha_bytes(raw), "pieces": len(manifest["pieces"]),
                      "canary_sha256": sha_file(canary)}))


# manifest
FROZEN_FILES = [
    "analysis/ds1000/freeze_n.py",
    "analysis/ds1000/analyse_n.py",
    "analysis/ds1000/n_stats.py",
    "analysis/ds1000/n_core.py",
    "analysis/ds1000/prep_n.py",
    "analysis/ds1000/serving_check.py",
    "analysis/whole_document/part_e.py",
    "analysis/crb_check.py",
    "analysis/crb_docs.py",
    "configs/models/qwen-7b.yaml",
    "configs/models/qwen-1.5b.yaml",
    "configs/models/qwen-14b.yaml",
    "analysis/common/pieces.py",
    "analysis/common/piece_runner.py",
    "adaptcode/evaluation/stats.py",
    "adaptcode/evaluation/docs_compat.py",
    "adaptcode/evaluation/canary.py",
    "adaptcode/evaluation/hashing.py",
    "adaptcode/prompt.py",
    "adaptcode/extract.py",
    "adaptcode/config.py",
    "adaptcode/pipeline.py",
    "configs/ds1000.yaml",
]


def cmd_manifest(_args) -> None:
    files = {rel: sha_file(DEMO / rel) for rel in FROZEN_FILES}
    results = sorted(p for p in core.OUT.glob("*") if p.is_file())
    models = {}
    for name in MODELS:
        rec = json.loads((OUT / name / "prompts.json").read_text())
        manifest_raw = (OUT / name / "manifest.json").read_bytes()
        manifest = json.loads(manifest_raw)
        models[name] = {"prompt_file_sha256": rec["prompt_file"]["sha256"], "prompt_rows": rec["prompt_file"]["rows"],
                        "conditions_sha256": sha_file(OUT / name / "conditions.jsonl"),
                        "split_manifest_sha256": sha_bytes(manifest_raw), "pin_sha256": manifest["pin_sha256"],
                        "canary_sha256": manifest["canary"]["sha256"], "pieces": len(manifest["pieces"]),
                        "provider_version": rec["provider_version"]}
    value = {"experiment": "N", "files": files,
             "prep_records": {p.name: sha_file(p) for p in results},
             "models": models}
    write_json(OUT / "freeze_manifest.json", value)
    print(json.dumps(models, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    c = sub.add_parser("canary")
    c.add_argument("model", choices=MODELS)
    c.add_argument("--measure", action="store_true")
    for name in ("prompts", "split"):
        s = sub.add_parser(name)
        s.add_argument("model", choices=MODELS)
    sub.add_parser("manifest")
    args = ap.parse_args()
    {"canary": cmd_canary, "prompts": cmd_prompts, "split": cmd_split, "manifest": cmd_manifest}[args.step](args)


if __name__ == "__main__":
    main()
