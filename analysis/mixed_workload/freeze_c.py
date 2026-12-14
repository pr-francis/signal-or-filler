"""Prepare six retrieval prompts per version-pinned task for the mixed stream."""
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

HERE = DEMO / "analysis" / "mixed_workload"
OUT = paths.MIXED_WORKLOAD / "part_c" / "freeze"
WORK = paths.ARTIFACTS / "mixed_workload" / "part_c"
PREP_WORK = paths.ARTIFACTS / "mixed_workload" / "prep"
U_OUT = paths.GITCHAMELEON
U_WORK = paths.ARTIFACTS / "gitchameleon"
N7B_CANARY = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "canary.jsonl"
MODEL = "qwen-7b"

# arm ids as everywhere in the project; arm 0 (no retrieval) is the saved GitChameleon A0 and is not generated again
ARMS = {1: ("docs", 1), 2: ("docs", 5), 3: ("stackoverflow", 1), 4: ("stackoverflow", 5),
        5: ("github", 1), 6: ("github", 5)}
UNIT_TOKENS, CONTEXT_TOKENS = 512, 2600
BATCH_SIZE, BATCHES_PER_PIECE = 64, 8
EXPECTED_TASKS, EXPECTED_PROMPTS = 184, 1104
LABEL = "W-C-qwen-7b"
BUNDLE = "wc_bundle_1.tar.gz"


def sha_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha_text(text: str) -> str:
    return sha_bytes(text.encode("utf-8"))


def sha_file(path: Path) -> str:
    return sha_bytes(Path(path).read_bytes())


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    # newline only: str.splitlines() would also split inside strings at U+2028
    opener = gzip.open if str(path).endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh.read().split("\n") if line.strip()]


# units
def cut(text: str, tokenizer, limit: int = UNIT_TOKENS) -> tuple[str, int]:
    """A text longer than the limit keeps its first `limit` tokens. Returns the text and its
    token count before the cut."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    return (text if len(ids) <= limit else tokenizer.decode(ids[:limit])), len(ids)


def docs_units(pool: list[dict], k: int, tokenizer) -> list[dict]:
    """The first k entries of the deduplicated GitChameleon pool, with the same token cap
    and source labels as the original documentation arm."""
    if len(pool) < k:
        raise SystemExit(f"the documentation pool has {len(pool)} entries, {k} are needed")
    out = []
    for entry in pool[:k]:
        text, full = cut(entry["full_text"], tokenizer)
        out.append({"text": text, "source": entry["source"], "tokens_full": full})
    return out


def web_units(units: list[dict], k: int, tokenizer) -> list[dict]:
    """The first k of the five StackOverflow or GitHub units of the preparation. They were cut at 512
    tokens when they were built; a longer one is refused, not cut again. The label is the document id, as
    in prompt template v1."""
    if len(units) < k:
        raise SystemExit(f"{len(units)} units, {k} are needed")
    out = []
    for u in units[:k]:
        n = len(tokenizer.encode(u["text"], add_special_tokens=False))
        if n > UNIT_TOKENS:
            raise SystemExit(f"a prepared unit has {n} tokens, more than {UNIT_TOKENS}")
        out.append({"text": u["text"], "source": u["doc_id"], "tokens_full": int(u["tokens_full"])})
    return out


def arm_units(arm: int, pool: list[dict], web: dict[str, list[dict]], tokenizer) -> list[dict]:
    source, k = ARMS[arm]
    return docs_units(pool, k, tokenizer) if source == "docs" else web_units(web[source], k, tokenizer)


def check_against_d(task_id: str, units: list[dict], committed: list[str]) -> None:
    """The first units of a documentation arm are the original condition D units. Check them against the
    committed retrieval record."""
    got = [sha_text(u["text"]) for u in units[:len(committed)]]
    if got != committed[:len(units)]:
        raise SystemExit(f"{task_id}: the documentation units differ from U's committed retrieval record")


def decode_hash() -> str:
    """Use a separate decode hash to distinguish mixed prompts from GitChameleon prompts."""
    from analysis.gitchameleon import freeze_u
    return "w-c-" + sha_text(json.dumps({"params": freeze_u.PARAMS, "wrapper": freeze_u.WRAPPER,
                                         "extraction": "raw-on-extraction-error-v1", "unit_tokens": UNIT_TOKENS,
                                         "context_tokens": CONTEXT_TOKENS, "arms": {str(a): list(v) for a, v in ARMS.items()},
                                         "base": freeze_u.decode_hash()}, sort_keys=True))[:24]


def prompt_hash(model_id: str, dh: str, messages: list[dict]) -> str:
    return sha_text(model_id + "‖" + dh + "‖" + json.dumps(messages, ensure_ascii=False, sort_keys=True))


def build(tasks: list[dict], pools: dict, web: dict, committed_d: dict, tokenizer, count_tokens, messages_of,
          model_id: str, dh: str, params: dict, require: dict, numpy_tasks: tuple) -> tuple[list[dict], list[dict]]:
    """The prompt rows and the condition map. `tasks` are GitChameleon roster rows; `pools[task]` the ranked
    documentation pool; `web[source][task]` the five units; `committed_d[task]` the checksums of the three original D
    units; `messages_of(task, units)` the GitChameleon wrapper; `count_tokens(messages)` the complete prompt's tokens."""
    rows, cmap, seen = [], [], set()
    for arm in sorted(ARMS):
        for row in tasks:
            t = row["task_id"]
            units = arm_units(arm, pools[t], {s: web[s][t] for s in web}, tokenizer)
            if ARMS[arm][0] == "docs":
                check_against_d(t, units, committed_d[t])
            kept = [len(tokenizer.encode(u["text"], add_special_tokens=False)) for u in units]
            if sum(kept) > CONTEXT_TOKENS:              # five units of 512 tokens are 2,560, below the cap
                raise SystemExit(f"{t} arm {arm}: the units exceed the context limit of {CONTEXT_TOKENS} tokens")
            messages = messages_of(row["task"], units)
            ph = prompt_hash(model_id, dh, messages)
            if ph in seen:
                raise SystemExit(f"{t} arm {arm}: a repeated prompt; every cell must have its own prompt")
            seen.add(ph)
            n = count_tokens(messages)
            rows.append({"prompt_hash": ph, "problem_id": t, "arm_id": arm, "condition": f"R{arm}",
                         "group_id": row["group_id"], "environment": row["image_id"], "model_id": model_id,
                         "decode_hash": dh, "messages": messages, "params": params, "prompt_tokens": n,
                         "require": require})
            cmap.append({"task_id": t, "arm_id": arm, "prompt_hash": ph, "prompt_tokens": n,
                         "group_id": row["group_id"], "environment": row["image_id"],
                         "numpy_1210_image": t.split("/")[-1] in numpy_tasks, "units": len(units),
                         "context_tokens": sum(kept), "unit_sha256": [sha_text(u["text"]) for u in units]})
    return rows, cmap


def cmd_prompts(_args) -> None:
    from analysis.gitchameleon import freeze_u, prep_u
    from analysis.gitchameleon import u_core as core

    if (WORK / "prompts.jsonl").exists():
        raise SystemExit("part C's prompts are built once")
    require, chat_tok = freeze_u.model_pin(MODEL)
    cut_tok = prep_u.tokenizer()                     # the tokenizer that cut the original units
    model_id = freeze_u.MODEL_ID[MODEL]
    tasks = core.roster()
    if len(tasks) != EXPECTED_TASKS:
        raise SystemExit(f"{len(tasks)} tasks, expected {EXPECTED_TASKS}")
    pools = {r["task_id"]: r["pool"] for r in read_jsonl(U_WORK / "units_d.jsonl")}
    committed_d = {r["task_id"]: [u["text_sha256"] for u in r["units"]] for r in read_jsonl(U_OUT / "retrieval_d.jsonl")}
    web = {s: {r["id"]: r["units"] for r in read_jsonl(PREP_WORK / f"u_units_{s}.jsonl.gz")}
           for s in ("stackoverflow", "github")}
    u_hashes = {r["prompt_hash"] for r in read_jsonl(U_OUT / "freeze" / MODEL / "conditions.jsonl")}

    def count_tokens(messages) -> int:
        return len(chat_tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True))

    dh = decode_hash()
    rows, cmap = build(tasks, pools, web, committed_d, cut_tok, count_tokens, core.context_messages, model_id, dh,
                       freeze_u.PARAMS, require, freeze_u.NUMPY_1210_TASKS)
    if len(rows) != EXPECTED_PROMPTS:
        raise SystemExit(f"{len(rows)} prompts, expected {EXPECTED_PROMPTS}")
    if u_hashes & {r["prompt_hash"] for r in rows}:
        raise SystemExit("a part C prompt shares its hash with a prompt of U")
    WORK.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in rows).encode("utf-8")
    (WORK / "prompts.jsonl").write_bytes(data)
    cmap_text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in cmap)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "conditions.jsonl").write_text(cmap_text)
    by_arm: dict[int, list[int]] = {}
    for r in cmap:
        by_arm.setdefault(r["arm_id"], []).append(r["prompt_tokens"])
    record = {"model": MODEL, "model_id": model_id, "decode_hash": dh, "params": freeze_u.PARAMS,
              "wrapper": freeze_u.WRAPPER, "require": require,
              "prompts": {"rows": len(rows), "sha256": sha_bytes(data),
                          "path": str((WORK / "prompts.jsonl").relative_to(DEMO))},
              "conditions_file_sha256": sha_bytes(cmap_text.encode()),
              "arms": {str(a): {"source": s, "k": k} for a, (s, k) in ARMS.items()},
              "prompt_tokens_by_arm": {str(a): {"total": sum(v), "mean": round(sum(v) / len(v), 1),
                                                "median": sorted(v)[len(v) // 2], "max": max(v)}
                                       for a, v in sorted(by_arm.items())},
              "prompt_tokens_total": sum(r["prompt_tokens"] for r in cmap),
              "inputs": {"units_d.jsonl": sha_file(U_WORK / "units_d.jsonl"),
                         "retrieval_d.jsonl": sha_file(U_OUT / "retrieval_d.jsonl"),
                         "u_units_stackoverflow.jsonl.gz": sha_file(PREP_WORK / "u_units_stackoverflow.jsonl.gz"),
                         "u_units_github.jsonl.gz": sha_file(PREP_WORK / "u_units_github.jsonl.gz"),
                         "u_conditions_qwen-7b": sha_file(U_OUT / "freeze" / MODEL / "conditions.jsonl")}}
    write_json(OUT / "prompts.json", record)
    print(json.dumps({k: record[k] for k in ("prompts", "decode_hash", "prompt_tokens_total", "prompt_tokens_by_arm")},
                     indent=1))


def cmd_split(_args) -> None:
    from analysis.common import pieces
    record = json.loads((OUT / "prompts.json").read_text())
    if sha_file(WORK / "prompts.jsonl") != record["prompts"]["sha256"]:
        raise SystemExit("prompts.jsonl differs from its record")
    manifest = pieces.split(WORK / "prompts.jsonl", LABEL, BATCH_SIZE, BATCHES_PER_PIECE, {}, "Tesla T4",
                            N7B_CANARY, WORK / "split")
    raw = (WORK / "split" / "manifest.json").read_bytes()
    (OUT / "manifest_answers.json").write_bytes(raw)
    print(json.dumps({"manifest_sha256": sha_bytes(raw), "pieces": len(manifest["pieces"]),
                      "batches": manifest["batches"], "pin_sha256": manifest["pin_sha256"],
                      "canary_sha256": sha_file(N7B_CANARY)}, indent=1))


def cmd_bundle(_args) -> None:
    from analysis.common import pieces
    manifest_path = WORK / "split" / "manifest.json"
    if manifest_path.read_bytes() != (OUT / "manifest_answers.json").read_bytes():
        raise SystemExit("the split's manifest differs from the frozen one")
    names = [p["id"] for p in json.loads(manifest_path.read_text())["pieces"]]
    sha = pieces.bundle(manifest_path, WORK / "split", names, [], WORK / BUNDLE)
    write_json(OUT / "bundle.json", {"file": BUNDLE, "sha256": sha, "pieces": names,
                                     "manifest_sha256": sha_file(manifest_path)})


FROZEN_FILES = [
    "analysis/mixed_workload/policy_c.py",
    "analysis/mixed_workload/freeze_c.py",
    "analysis/mixed_workload/analyse_c.py",
    "analysis/mixed_workload/prep_c.py",
    "analysis/mixed_workload/version_flag.py",
    "analysis/mixed_workload/analyse_b.py",
    "analysis/mixed_workload/freeze_b.py",
    "analysis/ds1000/analyse_n.py",
    "analysis/ds1000/n_stats.py",
    "configs/models/qwen-7b.yaml",
    "analysis/gitchameleon/u_core.py",
    "analysis/gitchameleon/freeze_u.py",
    "analysis/gitchameleon/analyse_u.py",
    "analysis/gitchameleon/prep_u.py",
    "analysis/gitchameleon/environments.py",
    "analysis/common/pieces.py",
    "analysis/common/piece_runner.py",
    "adaptcode/evaluation/conversation.py",
    "adaptcode/evaluation/gitchameleon.py",
    "adaptcode/evaluation/environments.py",
    "adaptcode/evaluation/hashing.py",
    "adaptcode/evaluation/scoring.py",
    "adaptcode/evaluation/score_worker.py",
    "adaptcode/evaluation/runner.py",
    "adaptcode/l1/features.py",
    "adaptcode/l1/library_rules.yaml",
    "bandits/base.py",
    "bandits/linucb.py",
    "artifacts/gitchameleon/hidden_asset_index.json",
]
# Records of the three families used in the mixed replay. They are pinned by checksum here, unread: the stored
# outcomes are what the replay uses, and they must be the bytes that existed at the freeze.
INPUT_RECORDS = [
    "results/ds1000/freeze/qwen-7b/conditions.jsonl",
    "results/controls/part_b/freeze/roster.json",
    "results/controls/part_b/freeze/conditions.jsonl",
    "results/controls/part_b/scores.jsonl",
    "results/gitchameleon/freeze/qwen-7b/conditions.jsonl",
    "results/gitchameleon/analysis/qwen-7b_scores.jsonl",
    "results/gitchameleon/engine.json",
    "results/mixed_workload/prep/part_c_keys.json",
    "results/mixed_workload/prep/version_flag_v2.json",
]
N7B_DB = paths.ARTIFACTS / "ds1000" / "qwen-7b" / "adaptcode.db"


def cmd_manifest(_args) -> None:
    files = {rel: sha_file(DEMO / rel) for rel in FROZEN_FILES}
    inputs = {rel: sha_file(DEMO / rel) for rel in INPUT_RECORDS}
    inputs["artifacts/ds1000/qwen-7b/adaptcode.db"] = sha_file(N7B_DB)     # the DS-1000 7B executions (not in git)
    records = {p.name: sha_file(p) for p in sorted(OUT.glob("*")) if p.is_file() and p.name != "freeze_manifest.json"}
    write_json(OUT / "freeze_manifest.json", {"experiment": "W part C", "files": files, "input_records": inputs,
                                              "records": records})
    print(json.dumps(records, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("prompts", "split", "bundle", "manifest"):
        sub.add_parser(name)
    args = ap.parse_args()
    {"prompts": cmd_prompts, "split": cmd_split, "bundle": cmd_bundle, "manifest": cmd_manifest}[args.step](args)


if __name__ == "__main__":
    main()
