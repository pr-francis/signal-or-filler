"""Build separate prompt files for zero-shot routing and answer generation."""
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

from analysis.ds1000 import n_core as ncore  # noqa: E402

HERE = DEMO / "analysis" / "mixed_workload"
OUT = paths.CONTROLS / "part_a" / "freeze"
WORK = paths.ARTIFACTS / "mixed_workload" / "qwen-7b"
FULL_DB = paths.ARTIFACTS / "full" / "adaptcode.db"
N7B_CANARY = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "canary.jsonl"
MODEL_FILE = paths.MODELS / "qwen-7b.yaml"

CA_STORED, CA_V2 = 7, 8                     # arm ids in W's database
CA_SOURCES = (("docs", 2), ("stackoverflow", 4), ("github", 6))   # the k = 5 arm of each source, in this order
CA_PER_SOURCE = 2
ROUTE_PARAMS = {"temperature": 0, "top_p": 1, "max_tokens": 16, "stop": []}
BATCH_SIZE, BATCHES_PER_PIECE = 64, 8

ROUTE_SYSTEM = "You decide where to look for help with a programming question. Reply with one word."
ROUTE_ASK = ("Which source would help most to answer this question: the library documentation, StackOverflow "
             "posts, or GitHub code? Reply with exactly one word: documentation, stackoverflow or github.")
ROUTE_ASK_NONE = ("Would a look-up help to answer this question, and if so, which source would help most: the "
                  "library documentation, StackOverflow posts, or GitHub code? Reply with exactly one word: "
                  "documentation, stackoverflow, github, or none if you can answer it without a look-up.")
ROUTERS = {"ZR": ROUTE_ASK, "ZN": ROUTE_ASK_NONE}


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_file(path: Path) -> str:
    return sha_bytes(path.read_bytes())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n")


def write_rows(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows)
    path.write_text(text, encoding="utf-8")
    return sha_bytes(text.encode("utf-8"))


def route_messages(router: str, question: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": ROUTE_SYSTEM},
            {"role": "user", "content": f"Question:\n{question}\n\n{ROUTERS[router]}"}]


def parse_route(reply: str, allow_none: bool) -> tuple[str, bool]:
    """The source the reply names first (documentation, stackoverflow, github, and for ZN none); a reply that
    names none of them falls back to documentation. Returns (choice, fell_back)."""
    text = reply.lower()
    keys = {"documentation": "docs", "docs": "docs", "doc ": "docs", "stackoverflow": "stackoverflow",
            "stack overflow": "stackoverflow", "github": "github", "git hub": "github"}
    if allow_none:
        keys["none"] = "none"
    hits = [(text.find(k), v) for k, v in keys.items() if text.find(k) >= 0]
    if not hits:
        return "docs", True
    return min(hits)[1], False


def stored_units() -> dict[str, list[dict]]:
    """Arm 7: the first two snippets of each stored k = 5 arm, docs then StackOverflow then GitHub."""
    con = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
    out: dict[str, list[dict]] = {}
    for source, arm in CA_SOURCES:
        for p, js in con.execute("SELECT problem_id, snippets_json FROM retrievals WHERE arm_id = ?", (arm,)):
            out.setdefault(p, []).extend(json.loads(js)[:CA_PER_SOURCE])
    con.close()
    return out


def v2_units(pids: list[str]) -> dict[str, list[dict]]:
    """Arm 8: the first two units of each source from retriever v2 (N's private unit files, checked unit by
    unit against N's committed record)."""
    public = {r["problem_id"]: r for r in map(json.loads, (ncore.OUT / "retrieval_v2.jsonl").read_text().splitlines())}
    out: dict[str, list[dict]] = {p: [] for p in pids}
    for source, _arm in CA_SOURCES:
        with gzip.open(ncore.WORK / f"units_{source}.jsonl.gz", "rt", encoding="utf-8") as stream:
            units = {row["problem_id"]: row.get("units") or [] for row in map(json.loads, stream)}
        for p in pids:
            chosen = units[p][:CA_PER_SOURCE]
            expected = [u["text_sha256"] for u in public[p]["sources"][source]["units"][:CA_PER_SOURCE]]
            if [ncore.sha_text(u["text"]) for u in chosen] != expected:
                raise SystemExit(f"arm 8 {p}: the private units differ from N's committed record")
            out[p].extend(chosen)
    return out


def make_database(path: Path, cfg: dict):
    from adaptcode.db import connect
    from adaptcode.pipeline import init_db
    if path.exists():
        raise SystemExit(f"{path} exists; W's prompts are built once, into a new database")
    path.parent.mkdir(parents=True, exist_ok=True)
    con = connect(path)
    init_db(con, cfg)
    full = sqlite3.connect(f"file:{FULL_DB}?mode=ro", uri=True)
    rows = full.execute("SELECT problem_id, ds1000_id, library, prompt, test_code, perturbation_origin_id, "
                        "perturbation_type, meta_json FROM problems ORDER BY problem_id").fetchall()
    full.close()
    con.executemany("INSERT INTO problems(problem_id, ds1000_id, library, prompt, test_code, reference_code, "
                    "perturbation_origin_id, perturbation_type, meta_json) VALUES (?,?,?,?,?,NULL,?,?,?)", rows)
    con.executemany("INSERT OR IGNORE INTO arms(arm_id, source, top_k, is_bandit_arm) VALUES (?,?,?,0)",
                    [(CA_STORED, "concat_all_stored", 6), (CA_V2, "concat_all_v2", 6)])
    con.execute("UPDATE arms SET is_bandit_arm = 0")
    con.commit()
    return con


def cmd_prompts(_args) -> None:
    from adaptcode.config import decode_hash, decode_params, load_config, model_identity, notebook_require, prompt_hash
    from adaptcode.db import add_condition
    from adaptcode.prompt import build_messages, full_prompt_text, model_tokenizer, truncate_snippets
    from analysis.ds1000.prep_n import questions

    cfg = load_config(MODEL_FILE)
    model, tok, dh, params = model_identity(cfg), model_tokenizer(cfg), decode_hash(cfg), decode_params(cfg)
    limits = cfg["pipeline"]["truncation"]
    require = notebook_require(model)
    qs = questions()
    pids = [q["problem_id"] for q in qs]
    prompt_of = {q["problem_id"]: q["prompt"] for q in qs}
    units = {CA_STORED: stored_units(), CA_V2: v2_units(pids)}
    con = make_database(WORK / "adaptcode.db", cfg)
    rows, seen, cmap = [], set(), []
    for arm in (CA_STORED, CA_V2):
        for p in sorted(pids):
            shown = units[arm][p]
            kept, ctx = truncate_snippets(shown, tok, limits["snippet"], limits["context"]) if shown else ([], 0)
            messages = build_messages(prompt_of[p], kept)
            ph = prompt_hash(model["model_id"], dh, full_prompt_text(messages))
            add_condition(con, p, arm, model["model_id"], dh, 0, ph)
            cmap.append({"problem_id": p, "condition": "CA-S" if arm == CA_STORED else "CA-V", "arm_id": arm,
                         "prompt_hash": ph, "units": len(kept), "context_tokens": ctx})
            if ph in seen:
                continue
            seen.add(ph)
            n_tok = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            con.execute("INSERT INTO prompts VALUES (?,?,?,?,?,?,?,?)",
                        (ph, p, arm, model["model_id"], dh, json.dumps(messages), n_tok, ctx))
            rows.append({"prompt_hash": ph, "problem_id": p, "arm_id": arm, "model_id": model["model_id"],
                         "decode_hash": dh, "messages": messages, "params": params, "prompt_tokens": n_tok,
                         "require": require})
    con.commit()
    con.close()
    answers_sha = write_rows(WORK / "prompts.jsonl", rows)
    route_rows, route_map, route_seen = [], [], set()
    route_dh = "route-v1-" + sha_bytes(json.dumps(ROUTE_PARAMS, sort_keys=True).encode())[:12]
    for router in ("ZR", "ZN"):
        for p in sorted(pids):
            messages = route_messages(router, prompt_of[p])
            ph = prompt_hash(model["model_id"], route_dh, full_prompt_text(messages))
            route_map.append({"problem_id": p, "router": router, "prompt_hash": ph})
            if ph in route_seen:
                continue                      # problems with the same question share one routing call
            route_seen.add(ph)
            n_tok = len(tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))
            route_rows.append({"prompt_hash": ph, "problem_id": p, "router": router, "model_id": model["model_id"],
                               "decode_hash": route_dh, "messages": messages, "params": ROUTE_PARAMS,
                               "prompt_tokens": n_tok, "require": require})
    route_sha = write_rows(WORK / "routing_prompts.jsonl", route_rows)
    cmap_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in cmap)
    rmap_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in route_map)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "conditions.jsonl").write_text(cmap_text)
    (OUT / "routing_conditions.jsonl").write_text(rmap_text)
    units_count = {c: {} for c in ("CA-S", "CA-V")}
    for r in cmap:
        units_count[r["condition"]][r["units"]] = units_count[r["condition"]].get(r["units"], 0) + 1
    tokens = {name: sorted(r["prompt_tokens"] for r in rr) for name, rr in
              (("answers", rows), ("routing", route_rows))}
    record = {"model_id": model["model_id"], "provider_version": model["provider_version"], "decode_hash": dh,
              "route_decode_hash": route_dh, "require": require,
              "answer_prompts": {"rows": len(rows), "sha256": answers_sha, "cells": len(cmap)},
              "routing_prompts": {"rows": len(route_rows), "sha256": route_sha, "cells": len(route_map)},
              "routing_conditions_file_sha256": sha_bytes(rmap_text.encode()),
              "conditions_file_sha256": sha_bytes(cmap_text.encode()), "units_per_prompt": units_count,
              "prompt_tokens": {k: {"total": sum(v), "median": v[len(v) // 2], "max": v[-1]} for k, v in tokens.items()},
              "inputs": {"retrieval_v2.jsonl": sha_file(ncore.OUT / "retrieval_v2.jsonl"),
                         "full_db_retrievals": "artifacts/full/adaptcode.db, table retrievals, arms 2, 4, 6"}}
    write_json(OUT / "prompts.json", record)
    print(json.dumps({k: record[k] for k in ("answer_prompts", "routing_prompts", "units_per_prompt", "prompt_tokens")}, indent=1))


def cmd_split(_args) -> None:
    from analysis.common import pieces
    record = json.loads((OUT / "prompts.json").read_text())
    out = {}
    for name, file, label in (("answers", "prompts.jsonl", "W-A-qwen-7b"), ("routing", "routing_prompts.jsonl", "W-A-route-qwen-7b")):
        if sha_file(WORK / file) != record[f"{'answer' if name == 'answers' else 'routing'}_prompts"]["sha256"]:
            raise SystemExit(f"{file} differs from its record")
        manifest = pieces.split(WORK / file, label, BATCH_SIZE, BATCHES_PER_PIECE, {}, "Tesla T4", N7B_CANARY,
                                WORK / f"split_{name}")
        raw = (WORK / f"split_{name}" / "manifest.json").read_bytes()
        (OUT / f"manifest_{name}.json").write_bytes(raw)
        out[name] = {"manifest_sha256": sha_bytes(raw), "pieces": len(manifest["pieces"]), "pin_sha256": manifest["pin_sha256"]}
    out["canary_sha256"] = sha_file(N7B_CANARY)
    print(json.dumps(out, indent=1))


FROZEN_FILES = [
    "analysis/mixed_workload/freeze_w.py",
    "analysis/mixed_workload/analyse_w.py",
    "configs/models/qwen-7b.yaml",
    "analysis/ds1000/n_stats.py",
    "analysis/common/pieces.py",
    "analysis/common/piece_runner.py",
    "adaptcode/prompt.py",
    "adaptcode/extract.py",
    "adaptcode/config.py",
]


def cmd_manifest(_args) -> None:
    files = {rel: sha_file(DEMO / rel) for rel in FROZEN_FILES}
    records = {p.name: sha_file(p) for p in sorted(OUT.glob("*")) if p.is_file() and p.name != "freeze_manifest.json"}
    write_json(OUT / "freeze_manifest.json", {"experiment": "W part A", "files": files, "records": records})
    print(json.dumps(records, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("prompts", "split", "manifest"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"prompts": cmd_prompts, "split": cmd_split, "manifest": cmd_manifest}[args.step](args)


if __name__ == "__main__":
    main()
