"""Compare reference-assisted retrieval with no context and ordinary documentation.

The evaluator prepares the 184 tasks using the local assent record and marker.
Keep prompt maps and names private. Report grouped contrasts for all tasks and
for the primary subset of 175."""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

import numpy as np

DEMO = Path(__file__).resolve().parents[2]
if str(DEMO) not in sys.path:
    sys.path.insert(0, str(DEMO))

from adaptcode import paths  # noqa: E402

from analysis.gitchameleon import u_core as core  # noqa: E402

SEALED_FIELD = "name_of_class_or_func"          # only sealed field read by the diagnostic
OWNERS = ("operator", "evaluator")
OUT = core.OUT / "diagnostic_b"
WORK = core.WORK / "diagnostic_b"
ASSENT = OUT / "assent.json"
MODELS = ("qwen-7b", "qwen-14b")
TOP_K, UNIT_TOKENS = core.TOP_K, core.UNIT_TOKENS      # 3 units of at most 512 tokens, as condition D
ATTEMPTS = 3
MIN_NAMED = 150        # fewer tasks with a readable name: stop, the field is not what the schema says
ROSTER_SIZE = 184      # frozen GitChameleon tasks; the assent covers these and no other dataset row
TIERS = ("exact", "suffix", "shortened")
BASES = ("generated", "reuse_d", "no_b_prompt")
# what the private condition map carries of a task's description, for the coverage counts of the analysis
DESCRIBE_KEYS = ("best_tier", "units", "units_by_tier", "units_with_zero_score", "units_also_in_d",
                 "unit_tokens_kept", "d_units", "d_unit_tokens_kept")
REUSE_RULE = ("If a task's B prompt is byte-identical to its own frozen D prompt for the same model, no new "
              "answer is generated: the stored D answer and its stored score stand in for B. This is a "
              "defined reuse rule, fixed before the field is opened. It is not a claim that greedy "
              "generation would give the same answer again in another session.")
_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*(?:\.[A-Za-z_][A-Za-z0-9_]*)*")


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False, default=float) + "\n",
                    encoding="utf-8")


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    data = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


# the seal
def check_assent(record: dict) -> None:
    """Both owners named, each with a date and a statement, for exactly this field and the 184 GitChameleon tasks."""
    if record.get("field") != SEALED_FIELD:
        raise SystemExit(f"the assent record is for field {record.get('field')!r}, not {SEALED_FIELD!r}")
    if record.get("roster_tasks") != ROSTER_SIZE:
        raise SystemExit(f"the assent record does not name U's {ROSTER_SIZE} frozen tasks as its roster")
    named = {a.get("owner"): a for a in record.get("assents", [])}
    for owner in OWNERS:
        entry = named.get(owner)
        if not entry or not entry.get("date") or not str(entry.get("statement", "")).strip():
            raise SystemExit(f"the assent record lacks a dated statement of {owner}")


def is_committed(path: Path, repo: Path | None = None) -> bool:
    """True if the file is tracked by git in this repository and has no uncommitted change."""
    root = subprocess.run(["git", "rev-parse", "--show-toplevel"], cwd=repo or DEMO, capture_output=True, text=True)
    top = root.stdout.strip()
    try:
        rel = str(path.resolve().relative_to(Path(top).resolve()))
    except ValueError:
        return False
    tracked = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=top, capture_output=True, text=True)
    dirty = subprocess.run(["git", "status", "--porcelain", "--", rel], cwd=top, capture_output=True, text=True)
    return tracked.returncode == 0 and not dirty.stdout.strip()


def require_assent(path: Path | None = None, committed: bool = True) -> dict:
    path = path or ASSENT
    if not path.exists():
        raise SystemExit("no assent record: the sealed field stays closed")
    record = json.loads(path.read_text())
    check_assent(record)
    if committed and not is_committed(path):
        raise SystemExit("the assent record is not committed as it stands")
    return record


SIDE_MARKER = WORK / "EVALUATOR_SIDE"


def require_evaluator_side(marker: Path | None = None) -> None:
    """The steps that read or carry the sealed field (`fieldcheck`, `build`, `prompts`, `split`) run on the
    evaluator's machine only. The committed assent record exists in every checkout, so it cannot tell the
    two sides apart: the evaluator creates this local, untracked marker file with his name in it. On the
    prompt side the file does not exist, and those steps refuse."""
    marker = marker or SIDE_MARKER
    if not marker.exists() or marker.read_text(encoding="utf-8").strip() != "evaluator":
        raise SystemExit("this step runs on the evaluator side only (evaluator's machine); the sealed field "
                         "stays closed here")


def authorized_roster() -> list[str]:
    """The example ids of the 184 frozen GitChameleon tasks: the roster must match the frozen
    condition map for both models. This list is the only authorization to read the sealed field."""
    ids = [str(row["example_id"]) for row in core.roster()]
    if len(ids) != ROSTER_SIZE or len(set(ids)) != ROSTER_SIZE:
        raise SystemExit(f"the roster does not hold {ROSTER_SIZE} distinct tasks")
    for model in MODELS:
        frozen = {c["task_id"].split("/")[-1] for c in read_jsonl(core.OUT / "freeze" / model / "conditions.jsonl")}
        if frozen != set(ids):
            raise SystemExit(f"the roster differs from the tasks of U's frozen condition map ({model})")
    return ids


def _row_id(line: str) -> str:
    """Only the example id of one dataset row. No other value of the row is kept."""
    kept = json.loads(line, object_pairs_hook=lambda pairs: {k: v for k, v in pairs if k == "example_id"})
    return str(kept["example_id"])


def _row_field(line: str):
    """Only the sealed field of one dataset row. Called for authorized rows and for no other."""
    kept = json.loads(line, object_pairs_hook=lambda pairs: {k: v for k, v in pairs if k == SEALED_FIELD})
    return kept.get(SEALED_FIELD)


def read_field(data: bytes, authorized: list[str]) -> tuple[dict[str, object], dict]:
    """The sealed field for the authorized example ids only. A row is identified by its example id first;
    if the id is not on the roster the row is passed over and its sealed field is not read."""
    wanted = set(authorized)
    values: dict[str, object] = {}
    passed_over = 0
    for line in data.decode("utf-8").split("\n"):
        if not line.strip():
            continue
        example_id = _row_id(line)
        if example_id not in wanted:
            passed_over += 1
            continue
        if example_id in values:
            raise SystemExit("an authorized task appears twice in the dataset")
        values[example_id] = _row_field(line)
    if set(values) != wanted:
        raise SystemExit(f"{len(wanted - set(values))} authorized tasks are not in the dataset")
    return values, {"dataset_rows": len(values) + passed_over, "rows_whose_field_was_read": len(values),
                    "rows_passed_over_unread": passed_over}


def sealed_values() -> tuple[dict[str, object], dict]:
    """The one sealed field, by example id, for the 184 GitChameleon tasks and no other row, with the access counts.
    Nothing else of a dataset row leaves this function."""
    require_assent()
    require_evaluator_side()
    roster = authorized_roster()
    from adaptcode.evaluation import gitchameleon as vp
    data = vp.DATASET.read_bytes()
    if hashlib.sha256(data).hexdigest() != vp.DATASET_SHA256:
        raise SystemExit("the pinned GitChameleon dataset bytes changed")
    return read_field(data, roster)


# names and units
def strip_calls(text: str) -> str:
    """The text without anything inside round or square brackets, nested ones included. Each bracketed part
    becomes one space, and a bracket that is never closed removes the rest of the text. This runs before the
    text is split, so that the arguments of a call can never become names."""
    out, depth = [], 0
    for ch in text:
        if ch in "([":
            if depth == 0:
                out.append(" ")
            depth += 1
        elif ch in ")]":
            if depth:
                depth -= 1
            else:
                out.append(" ")
        elif depth == 0:
            out.append(ch)
    return "".join(out)


def api_names(value) -> list[str]:
    """The API names a field value holds, in order, without repeats. The value must be a string; anything
    else gives no name. First everything inside round or square brackets is removed (`strip_calls`). Then the
    rest is split at commas, semicolons, slashes, white space and the words "and" and "or"; quotes,
    backticks and a trailing dot are removed; a piece that is not a dotted Python name after that is
    dropped."""
    if not isinstance(value, str):
        return []
    out = []
    for piece in re.split(r"[,;/\s]+|\band\b|\bor\b", strip_calls(value)):
        piece = piece.strip("`'\" \t.:")
        if piece and _NAME.fullmatch(piece) and piece not in out:
            out.append(piece)
    return out


def shorter_names(name: str) -> list[str]:
    """`np.linalg.norm` gives `linalg.norm`, `norm`: the name without its leading parts, longest first."""
    parts = name.split(".")
    return [".".join(parts[i:]) for i in range(1, len(parts))]


def candidate_units(qualified: list[str], name: str) -> tuple[list[int], str]:
    """The corpus units one API name selects, and the tier that found them.

    exact:     the unit's qualified name equals the name;
    suffix:    or else it ends with "." + name;
    shortened: or else it ends with "." + the name without its leading parts, the longest such name first
               (so an import alias in front, as in `np.linalg.norm`, does not hide the unit).
    The first tier that finds a unit is used."""
    exact = [i for i, q in enumerate(qualified) if q == name]
    if exact:
        return exact, "exact"
    suffix = [i for i, q in enumerate(qualified) if q.endswith("." + name)]
    if suffix:
        return suffix, "suffix"
    for short in shorter_names(name):
        found = [i for i, q in enumerate(qualified) if q == short or q.endswith("." + short)]
        if found:
            return found, "shortened"
    return [], "none"


def select_b(unit_ids: set[int], passages: list[tuple[int, int, int]], bodies: list[str],
             scores: dict[int, float], k: int = TOP_K) -> list[int]:
    """Up to k passages of the selected units: highest BM25 score against the task's query first (a passage
    the query does not reach scores zero), ties to the lower passage number, and a passage whose body is an
    exact duplicate of a kept one is skipped."""
    wanted = [p for p, (unit, _s, _e) in enumerate(passages) if unit in unit_ids]
    wanted.sort(key=lambda p: (-scores.get(p, 0.0), p))
    kept, seen = [], set()
    for p in wanted:
        key = bodies[p].strip()
        if key in seen:
            continue
        seen.add(key)
        kept.append(p)
        if len(kept) == k:
            break
    return kept


def cut(text: str, tokenizer, limit: int = UNIT_TOKENS) -> tuple[str, int, int]:
    """Condition D's cut: the text as it is when it has at most `limit` tokens, else its first `limit`."""
    ids = tokenizer.encode(text, add_special_tokens=False)
    return (text, len(ids), len(ids)) if len(ids) <= limit else (tokenizer.decode(ids[:limit]), len(ids), limit)


def task_units(value, row: dict, units: list[dict], passages: list[tuple[int, int, int]], texts: list[str],
               bodies: list[str], scores: dict[int, float], tokenizer) -> tuple[list[dict], dict]:
    """Diagnostic units for one task, and a description that holds no name and no text."""
    names = api_names(value)
    qualified = [u["q"] for u in units]
    order = {"exact": 0, "suffix": 1, "shortened": 2, "none": 3}
    chosen: dict[int, str] = {}                 # unit, and the best tier that found it
    tiers = []
    for name in names:
        found, tier = candidate_units(qualified, name)
        tiers.append(tier)
        for u in found:
            if u not in chosen or order[tier] < order[chosen[u]]:
                chosen[u] = tier
    out = []
    for p in select_b(set(chosen), passages, bodies, scores):
        unit = units[passages[p][0]]
        text, full, kept = cut(texts[p], tokenizer)
        out.append({"name": unit["q"], "text": text, "tokens_full": full, "tokens_kept": kept,
                    "score": round(scores.get(p, 0.0), 4), "text_sha256": core.sha_text(text),
                    "tier": chosen[passages[p][0]],
                    "source": core.source_label(row["library"], row["version"], unit["q"])})
    describe = {"value_type": type(value).__name__, "names": len(names),
                "best_tier": min(tiers, key=order.get) if tiers else "no name",
                "candidate_units": len(chosen), "units": len(out),
                "units_with_zero_score": sum(u["score"] == 0 for u in out),
                "units_by_tier": {t: sum(u["tier"] == t for u in out) for t in TIERS},
                "unit_tokens_kept": sum(u["tokens_kept"] for u in out)}
    return out, describe


# steps
def fieldcheck_record(mine: list[object], access: dict) -> dict:
    """Counts only; the evaluator procedure stops on every non-string type, even above 150 names."""
    names = [api_names(v) for v in mine]
    out = {"field": SEALED_FIELD, "tasks": len(mine), "access": access,
           "types": dict(Counter(type(v).__name__ for v in mine)),
           "empty_or_no_name": sum(not n for n in names),
           "names_per_task": dict(sorted(Counter(len(n) for n in names).items())),
           "names_with_a_dot": sum("." in x for n in names for x in n),
           "names_in_all": sum(len(n) for n in names)}
    out["tasks_with_a_name"] = len(mine) - out["empty_or_no_name"]
    out["unexpected_types"] = {kind: count for kind, count in out["types"].items() if kind != "str"}
    out["proceed"] = out["tasks_with_a_name"] >= MIN_NAMED and not out["unexpected_types"]
    return out


def cmd_fieldcheck(_args) -> None:
    values, access = sealed_values()
    out = fieldcheck_record([values[str(row["example_id"])] for row in core.roster()], access)
    write_json(OUT / "fieldcheck.json", out)
    print(json.dumps(out, indent=1))


def cmd_build(_args) -> None:
    check = OUT / "fieldcheck.json"
    if not check.exists() or not json.loads(check.read_text()).get("proceed"):
        raise SystemExit(f"run `fieldcheck` first; `build` needs at least {MIN_NAMED} tasks with a readable name "
                         "and no unexpected non-string types")
    values, access = sealed_values()
    # Do not trust an older permissive record or a stale `proceed` flag. Stop before loading a tokenizer,
    # corpus or index, and before writing private units, if the actual authorized values fail the gate.
    current = fieldcheck_record([values[str(row["example_id"])] for row in core.roster()], access)
    if not current["proceed"]:
        raise SystemExit(f"fieldcheck stop: {current['tasks_with_a_name']} tasks with a readable name; "
                         f"unexpected non-string values: {sum(current['unexpected_types'].values())}")
    from analysis.gitchameleon import prep_u
    tok = prep_u.tokenizer()
    index_rows = {r["environment_key"]: r for r in json.loads((core.OUT / "index_manifest.json").read_text())["rows"]}
    d_public = {r["task_id"]: r for r in read_jsonl(core.OUT / "retrieval_d.jsonl")}
    by_env: dict[str, list[dict]] = {}
    for row in core.roster():
        by_env.setdefault(row["environment_key"], []).append(row)
    private, described = [], []
    for key in sorted(by_env):
        units = prep_u.load_units(key)
        texts, passages = core.corpus_passages(units)
        if core.sha_text(json.dumps(passages)) != index_rows[key]["passages_sha256"]:
            raise SystemExit(f"passages of {key[:12]} differ from the index manifest")
        bodies = [core.unit_body(units[u])[s:e] for u, s, e in passages]
        index = core.load_index(core.WORK / "index" / key, len(texts))
        for row in by_env[key]:
            scores = dict(index.ranked(core.query_text(row["task"]), len(texts)))
            b_units, describe = task_units(values[str(row["example_id"])], row, units, passages, texts, bodies,
                                           scores, tok)
            d_units = d_public[row["task_id"]]["units"]
            d_shas = {u["text_sha256"] for u in d_units}
            describe["units_also_in_d"] = sum(u["text_sha256"] in d_shas for u in b_units)
            describe["d_units"] = len(d_units)
            describe["d_unit_tokens_kept"] = sum(u["tokens_kept"] for u in d_units)
            describe["numpy_1210_image"] = row["example_id"] in NUMPY_1210
            private.append({"task_id": row["task_id"], "units": b_units, "describe": describe})
            described.append(describe)
    order = {row["task_id"]: i for i, row in enumerate(core.roster())}
    paired = sorted(zip(private, described), key=lambda item: order[item[0]["task_id"]])
    private, described = [p for p, _ in paired], [d for _, d in paired]
    sha = write_jsonl(WORK / "units_b.jsonl", private)
    write_json(OUT / "build.json", public_record(described, sha))
    print(json.dumps(json.loads((OUT / "build.json").read_text()), indent=1))


NUMPY_1210 = {"66", "67", "68", "70", "76", "77", "78", "79", "80"}


def coverage(rows: list[dict]) -> dict:
    """Coverage, matching tier, overlap with condition D and unit token counts over task descriptions.
    Counts only. The shortened tier is a heuristic match and is counted separately."""
    with_units = [r for r in rows if r["units"]]
    by_tier = {t: sum(r["units_by_tier"][t] for r in rows) for t in TIERS}
    return {"best_tier": dict(sorted(Counter(str(r["best_tier"]) for r in rows).items())),
            "units_per_task": dict(sorted(Counter(str(r["units"]) for r in rows).items())),
            "tasks_with_units": len(with_units), "units": sum(r["units"] for r in rows),
            "units_by_tier": by_tier,
            "tasks_with_units_from_exact_or_suffix_only": sum(r["units_by_tier"]["shortened"] == 0
                                                              for r in with_units),
            "tasks_with_a_shortened_tier_unit": sum(r["units_by_tier"]["shortened"] > 0 for r in with_units),
            "tasks_whose_units_are_all_shortened_tier": sum(r["units_by_tier"]["shortened"] == r["units"]
                                                            for r in with_units),
            "units_with_zero_score": sum(r["units_with_zero_score"] for r in rows),
            "units_also_in_d": sum(r["units_also_in_d"] for r in rows),
            "tasks_whose_units_are_all_in_d": sum(r["units_also_in_d"] == r["units"] for r in with_units),
            "tasks_with_no_unit_in_d": sum(r["units_also_in_d"] == 0 for r in with_units),
            "unit_tokens_kept": {"B": sum(r["unit_tokens_kept"] for r in rows),
                                 "D_same_tasks": sum(r.get("d_unit_tokens_kept", 0) for r in rows),
                                 "D_units_same_tasks": sum(r.get("d_units", 0) for r in rows)}}


def public_record(described: list[dict], units_sha: str) -> dict:
    """Counts only. Nothing here names an API, a unit or a task."""
    def counts(rows, field):
        return dict(sorted(Counter(str(r[field]) for r in rows).items()))

    def block(rows):
        return {"tasks": len(rows), "value_types": counts(rows, "value_type"),
                "names_per_task": counts(rows, "names"), **coverage(rows)}

    return {"field": SEALED_FIELD, "top_k": TOP_K, "unit_tokens": UNIT_TOKENS,
            "note": "the shortened tier is a heuristic match, not verified API identity; its coverage is "
                    "given separately",
            "all_184": block(described),
            "primary_175": block([r for r in described if not r["numpy_1210_image"]]),
            "private_units_sha256": units_sha}


def cmd_prompts(args) -> None:
    from analysis.gitchameleon import freeze_u
    require_assent()
    require_evaluator_side()
    build = json.loads((OUT / "build.json").read_text())
    path = WORK / "units_b.jsonl"
    if core.file_sha(path) != build["private_units_sha256"]:
        raise SystemExit("the private units differ from the build record")
    private = read_jsonl(path)
    units = {r["task_id"]: r["units"] for r in private}
    described = {r["task_id"]: r["describe"] for r in private}
    require, tok = freeze_u.model_pin(args.model)
    model_id = freeze_u.MODEL_ID[args.model]
    frozen = {c["prompt_hash"]: (c["task_id"], c["condition"])
              for c in read_jsonl(core.OUT / "freeze" / args.model / "conditions.jsonl")}
    rows, cmap = prompt_rows(core.roster(), units, model_id, freeze_u.decode_hash(), freeze_u.PARAMS, require,
                             lambda m: len(tok.apply_chat_template(m, tokenize=True, add_generation_prompt=True)),
                             lambda m: freeze_u.prompt_hash(model_id, m), frozen, described)
    work = WORK / args.model
    sha = write_jsonl(work / "prompts.jsonl", rows)
    cmap_sha = write_jsonl(work / "conditions.jsonl", cmap)
    basis = Counter(c["basis"] for c in cmap)
    if sum(basis.values()) != ROSTER_SIZE:
        raise SystemExit("the condition map does not hold one row for each of the 184 tasks")
    write_json(OUT / args.model / "prompts.json", {
        "model": args.model, "model_id": freeze_u.MODEL_ID[args.model], "decode_hash": freeze_u.decode_hash(),
        "params": freeze_u.PARAMS, "wrapper": freeze_u.WRAPPER, "require": require,
        "prompt_file": {"rows": len(rows), "sha256": sha},
        "private_conditions_sha256": cmap_sha, "private_units_sha256": build["private_units_sha256"],
        "condition_map_rows": len(cmap),
        "tasks_by_basis": {b: basis.get(b, 0) for b in BASES},
        "reuse_rule": REUSE_RULE,
        "complete_prompt_tokens_of_generated_prompts": core.summary([r["prompt_tokens"] for r in rows])
        if rows else None})
    print(json.dumps({"model": args.model, "rows": len(rows), "sha256": sha,
                      "tasks_by_basis": {b: basis.get(b, 0) for b in BASES}}))


def prompt_rows(tasks: list[dict], units: dict[str, list[dict]], model_id: str, decode_hash: str, params: dict,
                require: dict, count_tokens, hash_prompt, frozen: dict[str, tuple[str, str]] | None = None,
                described: dict[str, dict] | None = None) -> tuple[list[dict], list[dict]]:
    """The diagnostic prompt file and the condition map. The map holds one row for EVERY task, with its basis:

    generated     the task has units and its B prompt is new: one row in the prompt file;
    reuse_d       the task has units and its B prompt is byte-identical to its own frozen D prompt for this
                  model: no new prompt, the stored D answer and score stand in for B (REUSE_RULE);
    no_b_prompt   the task has no unit. Its B prompt would be the baseline prompt itself, so its A0 answer stands in.

    A B prompt that equals any other frozen prompt in the original run, or the B prompt of another task, stops the build."""
    frozen = frozen or {}
    described = described or {}
    rows, cmap = [], []
    for row in tasks:
        t = row["task_id"]
        mine = units.get(t) or []
        extra = {k: described[t][k] for k in DESCRIBE_KEYS if t in described and k in described[t]}
        base = {"task_id": t, "condition": "B", "group_id": row["group_id"], "environment": row["image_id"],
                "numpy_1210_image": t.split("/")[-1] in NUMPY_1210, **extra}
        if not mine:
            cmap.append({**base, "basis": "no_b_prompt", "prompt_hash": None, "prompt_tokens": None})
            continue
        messages = core.context_messages(row["task"], mine)
        ph = hash_prompt(messages)
        n = count_tokens(messages)
        if ph in frozen:
            if frozen[ph] != (t, "D"):
                raise SystemExit("a B prompt equals a frozen prompt of U that is not the task's own D prompt")
            cmap.append({**base, "basis": "reuse_d", "prompt_hash": ph, "prompt_tokens": n})
            continue
        rows.append({"prompt_hash": ph, "problem_id": t, "condition": "B", "group_id": row["group_id"],
                     "environment": row["image_id"], "model_id": model_id, "decode_hash": decode_hash,
                     "messages": messages, "params": params, "prompt_tokens": n, "require": require})
        cmap.append({**base, "basis": "generated", "prompt_hash": ph, "prompt_tokens": n})
    if len({r["prompt_hash"] for r in rows}) != len(rows):
        raise SystemExit("two tasks share a B prompt")
    return rows, cmap


def cmd_split(args) -> None:
    from analysis.common import pieces
    from analysis.gitchameleon import freeze_u
    require_assent()
    require_evaluator_side()
    work = WORK / args.model
    record = json.loads((OUT / args.model / "prompts.json").read_text())
    if core.file_sha(work / "prompts.jsonl") != record["prompt_file"]["sha256"]:
        raise SystemExit("the prompt file differs from its record")
    canary = paths.ARTIFACTS / "ds1000" / args.model / "canary.jsonl"
    manifest = pieces.split(work / "prompts.jsonl", f"U-B-{args.model}", freeze_u.BATCH_SIZE,
                            freeze_u.BATCHES_PER_PIECE, freeze_u.ENV[args.model], "Tesla T4", canary, work / "split")
    raw = (work / "split" / "manifest.json").read_bytes()
    record["split_manifest_sha256"] = hashlib.sha256(raw).hexdigest()
    record["pin_sha256"] = manifest["pin_sha256"]
    record["pieces"] = len(manifest["pieces"])
    write_json(OUT / args.model / "prompts.json", record)
    print(json.dumps({k: record[k] for k in ("split_manifest_sha256", "pin_sha256", "pieces")}))


def cmd_record(args) -> None:
    """The merge record of diagnostic answers for a model, from the split folder after `pieces.py merge`: checksums
    only. It is committed and pushed before any hidden test; `score` refuses otherwise."""
    require_assent()
    require_evaluator_side()
    work = WORK / args.model
    merged, split = work / "generations.jsonl", work / "split"
    record = json.loads((OUT / args.model / "prompts.json").read_text())
    manifest_sha = core.file_sha(split / "manifest.json")
    if manifest_sha != record.get("split_manifest_sha256"):
        raise SystemExit("the split manifest differs from the prompt record")
    rows = read_jsonl(merged)
    if len(rows) != record["prompt_file"]["rows"]:
        raise SystemExit("the merged answers do not hold one answer for each prompt of the prompt file")
    report = json.loads((work / "merge_report.json").read_text())
    if report.get("answers_exactly_once") is not True or report.get("errors"):
        raise SystemExit("the merge report does not show every prompt answered exactly once without errors")
    attempts = sorted((split / "attempts").glob("*/*.jsonl")) if (split / "attempts").exists() else []
    write_json(OUT / "run" / args.model / "merge_report.json", report)
    write_json(OUT / "run" / args.model / "merged.json", {
        "experiment": "U, diagnostic B", "model": args.model, "manifest_sha256": manifest_sha,
        "prompt_file_sha256": record["prompt_file"]["sha256"],
        "merged_sha256": core.file_sha(merged), "rows": len(rows),
        "merge_report_sha256": core.file_sha(OUT / "run" / args.model / "merge_report.json"),
        "attempt_files": {str(f.relative_to(split)): core.file_sha(f) for f in attempts},
        "note": "committed before any hidden test of B's answers is run"})
    print(json.dumps({"model": args.model, "rows": len(rows), "merged_sha256": core.file_sha(merged)}))


# what is enforced before scoring
def check_scoring_inputs(prompts_record: dict, merge_record: dict, cmap_sha256: str, merged_sha256: str,
                         cmap: list[dict], answers: list[dict]) -> dict[str, dict]:
    """The checks between the committed records and the private files, before any hidden test. Returns the
    answers by prompt hash. Every generated prompt must have exactly one answer, and there is no other."""
    if cmap_sha256 != prompts_record.get("private_conditions_sha256"):
        raise SystemExit("the condition map differs from the checksum in the committed prompt record")
    if not merge_record.get("merged_sha256") or merged_sha256 != merge_record["merged_sha256"]:
        raise SystemExit("B's merged answers differ from the committed merge record")
    if not prompts_record.get("split_manifest_sha256") or \
            merge_record.get("manifest_sha256") != prompts_record["split_manifest_sha256"]:
        raise SystemExit("the merge record is not for the split that the prompt record pins")
    tasks = [c["task_id"] for c in cmap]
    if len(tasks) != ROSTER_SIZE or len(set(tasks)) != ROSTER_SIZE:
        raise SystemExit("the condition map does not hold one row for each of the 184 tasks")
    if any(c.get("basis") not in BASES for c in cmap):
        raise SystemExit("a row of the condition map has no known basis")
    basis = Counter(c["basis"] for c in cmap)
    if {b: basis.get(b, 0) for b in BASES} != prompts_record.get("tasks_by_basis"):
        raise SystemExit("the condition map's counts differ from the committed prompt record")
    wanted = [c["prompt_hash"] for c in cmap if c["basis"] == "generated"]
    got = [a["prompt_hash"] for a in answers]
    if len(set(wanted)) != len(wanted) or sorted(got) != sorted(wanted):
        raise SystemExit(f"the merged answers do not answer each generated B prompt exactly once "
                         f"({len(wanted)} prompts, {len(got)} answers)")
    return {a["prompt_hash"]: a for a in answers}


def scoring_inputs(model: str, with_answers: bool = True) -> tuple[list[dict], dict[str, dict]]:
    """The condition map and the answers, after the committed records are enforced: the prompt record and the merge record must be committed as they stand, and the private
    files must match the checksums they hold."""
    prompts_path = OUT / model / "prompts.json"
    merge_path = OUT / "run" / model / "merged.json"
    for path, what in ((prompts_path, "prompt record"), (merge_path, "merge record")):
        if not path.exists():
            raise SystemExit(f"{model}: there is no {what}; nothing is scored")
        if not is_committed(path):
            raise SystemExit(f"{model}: the {what} is not committed as it stands; nothing is scored")
    cmap_path, merged = WORK / model / "conditions.jsonl", WORK / model / "generations.jsonl"
    answers = read_jsonl(merged)
    by_hash = check_scoring_inputs(json.loads(prompts_path.read_text()), json.loads(merge_path.read_text()),
                                   core.file_sha(cmap_path), core.file_sha(merged), read_jsonl(cmap_path), answers)
    return read_jsonl(cmap_path), (by_hash if with_answers else {})


def cmd_score(args) -> None:
    """GitChameleon scoring rule on diagnostic answers, with the same score cache, so that a module the evaluator
    already scored for the task is not scored again. Prints counts only."""
    from adaptcode.evaluation.conversation import accepted_module
    from adaptcode.evaluation.scoring import score as isolated_score
    from analysis.gitchameleon import analyse_u
    from analysis.gitchameleon.prep_u import require_attested

    require_assent()
    cmap, by_hash = scoring_inputs(args.model)
    require_attested()
    assets = {row["path"]: row for row in json.loads(analyse_u.HIDDEN_INDEX.read_text())["files"]}
    out_dir = core.WORK / args.model / "scores"
    out_dir.mkdir(parents=True, exist_ok=True)
    scored = []
    for c in cmap:
        if c["basis"] != "generated":
            continue
        module, extraction_error = accepted_module(by_hash[c["prompt_hash"]]["raw_response"])
        msha, t = core.sha_text(module), c["task_id"]
        asset = assets["dataset/hidden_tests/test_sample_" + t.split("/")[-1] + ".py"]
        raw = (analyse_u.HIDDEN / (asset["git_blob_sha1"] + ".py")).read_bytes()
        if hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() != asset["git_blob_sha1"]:
            raise SystemExit("official hidden pytest bytes differ from the pinned Git blob")
        spec = {"task_id": t, "environment": c["environment"], "module_sha256": msha, "experiment": "U",
                "model": args.model}
        path = out_dir / f"{analyse_u.number(t)}_{msha[:16]}.json"
        attempts = json.loads(path.read_text()) if path.exists() else []
        while (not attempts or attempts[-1]["result"]["status"] == "unavailable") and len(attempts) < ATTEMPTS:
            attempts.append(isolated_score(spec, module, raw.decode()))
            path.write_text(json.dumps(attempts, sort_keys=True) + "\n")
        last = attempts[-1]["result"]
        scored.append({**c, "module_sha256": msha, "extraction_error": extraction_error, "status": last["status"],
                       "passed": last["passed"], "reason": last["reason"], "class": analyse_u.classify(t, last),
                       "attempts": len(attempts)})
    write_jsonl(WORK / args.model / "scores_b.jsonl", scored)
    print(json.dumps({"generated_prompts": sum(c["basis"] == "generated" for c in cmap), "cells": len(scored),
                      "classes": dict(sorted(Counter(r["class"] for r in scored).items()))}))


# analysis
def b_cells(u_scores: list[dict], b_scores: list[dict], cmap: list[dict]) -> dict:
    """Original GitChameleon cells with diagnostic outcomes beside them, by the condition map's explicit basis for each task:

    generated     the diagnostic score row. If it is missing, the analysis stops: an A0 cell never fills that gap;
    reuse_d       the task's stored D cell (REUSE_RULE), so B minus D is zero and B minus A0 is D minus A0;
    no_b_prompt   the task's A0 cell, so B minus A0 is zero and B minus D stays A0 minus D.

    A task without a row in the map, a score row for a task that has no generated prompt, two score rows for
    one task, or a score row for another prompt than the map's all stop the analysis."""
    cells = {(r["task_id"], r["condition"]): r for r in u_scores}
    by_task: dict[str, dict] = {}
    for r in b_scores:
        if r["task_id"] in by_task:
            raise SystemExit("two B score rows for one task")
        by_task[r["task_id"]] = r
    mapped = {}
    for c in cmap:
        if c["task_id"] in mapped:
            raise SystemExit("two rows of the condition map for one task")
        mapped[c["task_id"]] = c
    u_tasks = {t for (t, cond) in cells if cond == "A0"}
    if u_tasks != set(mapped):
        raise SystemExit("the condition map and U's scored tasks are not the same set; no cell is filled in")
    for t, c in mapped.items():
        info = {k: c[k] for k in DESCRIBE_KEYS if k in c}
        basis = c.get("basis")
        if basis == "generated":
            if t not in by_task:
                raise SystemExit("a generated B prompt has no score row: scoring is incomplete, and an A0 "
                                 "answer is never used in its place")
            if by_task[t].get("prompt_hash") != c["prompt_hash"]:
                raise SystemExit("a B score row is for another prompt than the condition map names")
            cells[(t, "B")] = {**by_task[t], **info, "condition": "B", "basis": "generated"}
        elif basis == "reuse_d":
            if t in by_task:
                raise SystemExit("a B score row exists for a task whose D answer is reused")
            if cells[(t, "D")].get("prompt_hash") != c["prompt_hash"]:
                raise SystemExit("a reused D cell is not the cell of the prompt the condition map names")
            cells[(t, "B")] = {**cells[(t, "D")], **info, "condition": "B", "basis": "reuse_d"}
        elif basis == "no_b_prompt":
            if t in by_task:
                raise SystemExit("a B score row exists for a task recorded as having no B prompt")
            cells[(t, "B")] = {**cells[(t, "A0")], **info, "condition": "B", "basis": "no_b_prompt",
                               "no_b_prompt": True}
        else:
            raise SystemExit("a row of the condition map has no known basis")
    return cells


def accounting(cells: dict, tasks: list[dict]) -> dict:
    """Every B cell of the population, by basis and by score class. The parts must add up to the tasks, or
    the analysis stops. Counts only."""
    def score_class(r: dict) -> str:
        if r.get("class"):
            return r["class"]
        return "unavailable" if r["status"] != "scored" else ("passed" if r["passed"] else "failed")

    rows = [cells[(t["task_id"], "B")] for t in tasks]
    by_basis = {b: [r for r in rows if r["basis"] == b] for b in BASES}
    out = {"tasks": len(tasks), "by_basis": {b: len(v) for b, v in by_basis.items()},
           "classes_by_basis": {b: dict(sorted(Counter(score_class(r) for r in v).items()))
                                for b, v in by_basis.items()},
           "scored": sum(r["status"] == "scored" for r in rows),
           "unscored": sum(r["status"] != "scored" for r in rows),
           "generated_scored": sum(r["status"] == "scored" for r in by_basis["generated"]),
           "generated_unscored": sum(r["status"] != "scored" for r in by_basis["generated"]),
           "classes_of_U_cells": {c: dict(sorted(Counter(score_class(cells[(t["task_id"], c)])
                                                         for t in tasks).items())) for c in ("A0", "D", "P")}}
    if sum(out["by_basis"].values()) != len(tasks) or out["scored"] + out["unscored"] != len(tasks) \
            or any(sum(v.values()) != out["by_basis"][b] for b, v in out["classes_by_basis"].items()):
        raise SystemExit("the score accounting does not add up; nothing is reported")
    return out


def public_contrast(value: dict) -> dict:
    """A contrast without task ids: the list of unscored pairs becomes its length."""
    out = {k: v for k, v in value.items() if k != "unscored_pairs"}
    out["unscored_pairs"] = len(value.get("unscored_pairs", []))
    return out


def analyse(cells: dict, tasks: list[dict]) -> dict:
    from adaptcode.evaluation.stats import holm
    from analysis.gitchameleon.analyse_u import contrast
    account = accounting(cells, tasks)
    a, d = contrast(cells, tasks, "B", "A0"), contrast(cells, tasks, "B", "D")
    h = holm([a["p_signflip"], d["p_signflip"]])
    row = lambda t: cells[(t["task_id"], "B")]  # noqa: E731
    covered = [t for t in tasks if row(t)["basis"] != "no_b_prompt"]
    generated = [t for t in tasks if row(t)["basis"] == "generated"]
    exact = [t for t in covered if "units_by_tier" in row(t) and row(t)["units_by_tier"]["shortened"] == 0]
    out = {"tasks": len(tasks), "tasks_with_b_documentation": len(covered),
           "tasks_with_a_generated_b_prompt": len(generated), "accounting": account,
           "B_minus_A0": {**public_contrast(a), "holm": h[0]}, "B_minus_D": {**public_contrast(d), "holm": h[1]},
           "pass_rates": {c: float(np.mean([bool(cells[(t["task_id"], c)]["passed"]) for t in tasks]))
                          for c in ("A0", "D", "P", "B")},
           "reading": "B minus D compares two documentation-selection procedures; the passages, their number "
                      "and their length may all differ, so it does not isolate retrieval quality. B is not an "
                      "upper bound on what the right documentation could achieve. An inconclusive contrast "
                      "does not locate a bottleneck."}
    described = [row(t) for t in tasks if "units_by_tier" in row(t)]
    if described:
        out["coverage"] = coverage(described)
        out["coverage"]["note"] = ("the shortened tier is a heuristic match, not verified API identity; its "
                                   "coverage is the three shortened-tier counts")
    tokens = lambda c, ts: [cells[(t["task_id"], c)].get("prompt_tokens") for t in ts]  # noqa: E731
    if covered and all(x is not None for c in ("A0", "D", "B") for x in tokens(c, covered)):
        out["mean_complete_prompt_tokens_on_tasks_with_b_documentation"] = {
            c: float(np.mean(tokens(c, covered))) for c in ("A0", "D", "B")}
    if covered and len(covered) < len(tasks):
        out["only_tasks_with_b_documentation"] = {
            "tasks": len(covered),
            "B_minus_A0": public_contrast(contrast(cells, covered, "B", "A0")),
            "B_minus_D": public_contrast(contrast(cells, covered, "B", "D"))}
    if exact and len(exact) < len(covered):
        out["only_tasks_matched_by_exact_or_suffix"] = {
            "tasks": len(exact),
            "B_minus_A0": public_contrast(contrast(cells, exact, "B", "A0")),
            "B_minus_D": public_contrast(contrast(cells, exact, "B", "D"))}
    return out


def cmd_analyse(args) -> None:
    from analysis.gitchameleon import analyse_u
    require_assent()
    cmap, _ = scoring_inputs(args.model, with_answers=False)
    cells = b_cells(read_jsonl(analyse_u.OUT / f"{args.model}_scores.jsonl"),
                    read_jsonl(WORK / args.model / "scores_b.jsonl"), cmap)
    result = {"model": args.model, "field": SEALED_FIELD, "reuse_rule": REUSE_RULE,
              "primary_175": analyse(cells, analyse_u.population(args.model, True)),
              "sensitivity_184": analyse(cells, analyse_u.population(args.model, False))}
    write_json(OUT / f"{args.model}.json", result)
    p = result["primary_175"]
    print(json.dumps({"model": args.model, "accounting": p["accounting"]["by_basis"],
                      "generated_unscored": p["accounting"]["generated_unscored"],
                      "B-A0": p["B_minus_A0"]["diff_pp"], "ci_B-A0": p["B_minus_A0"]["ci_pp"],
                      "B-D": p["B_minus_D"]["diff_pp"], "ci_B-D": p["B_minus_D"]["ci_pp"]}, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="step", required=True)
    for name in ("fieldcheck", "build"):
        sub.add_parser(name)
    for name in ("prompts", "split", "record", "score", "analyse"):
        s = sub.add_parser(name)
        s.add_argument("model", choices=MODELS)
    args = ap.parse_args()
    {"fieldcheck": cmd_fieldcheck, "build": cmd_build, "prompts": cmd_prompts, "split": cmd_split,
     "record": cmd_record, "score": cmd_score, "analyse": cmd_analyse}[args.step](args)


if __name__ == "__main__":
    main()
