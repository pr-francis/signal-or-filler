"""Deterministic evaluator-side preparation for the NdonnxEval documentation check.

Only :func:`reconstruct_u_donor_pools` and the command-line interface perform I/O.
The main preparation function accepts ordinary Python objects and an injectable
tokenizer, which makes every protocol rule testable with small synthetic inputs.
Public output is deliberately count-only; prompt and per-task records are kept in
separate private structures.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import os
from pathlib import Path
import tarfile
import tempfile
from typing import Any, Callable, Iterable, Mapping, Sequence

from adaptcode.evaluation import conversation
from analysis.ndonnxeval import fresh_feasibility
from analysis.ndonnxeval.experiment import (
    ARMS,
    MODELS,
    RECALL_PROBE_SIZE,
    SEED,
    TOP_K,
    TOTAL_CONTEXT_TOKENS,
    UNIT_TOKENS,
)
from analysis.ndonnxeval.experiment.extract_api import (
    extract_target_calls,
    match_calls_to_corpus,
    select_reference_passages,
    shared_api_dependence,
)
from analysis.gitchameleon import diagnostic_b, u_core

GC_REVISION = "3a1b6045a6b2a276bd24d715589cb041f8eccb93"
NDONNX_VERSION = "0.17.1"
PYTHON_VERSION = "3.11.14"


def canonical_json(value: Any) -> str:
    """The canonical byte representation used for prompt identities."""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _jsonl(source: Any) -> list[dict]:
    if source is None:
        return []
    if isinstance(source, (str, os.PathLike)):
        path = Path(source)
        text = path.read_text(encoding="utf-8")
    elif isinstance(source, str):
        text = source
    else:
        return [dict(row) for row in source]
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def _json(source: Any) -> Any:
    if isinstance(source, (str, os.PathLike)):
        return json.loads(Path(source).read_text(encoding="utf-8"))
    return source


def task_id(task: Mapping[str, Any]) -> str:
    value = task.get("task_id", task.get("id"))
    if value is None:
        raise ValueError("every task needs an id or task_id")
    return str(value)


def _token_count(text: str, tokenizer: Any) -> int:
    return len(tokenizer.encode(text, add_special_tokens=False))


def prompt_token_count(messages: Sequence[Mapping[str, str]], tokenizer: Any) -> int:
    """Count the actual chat prompt when possible, with a deterministic offline fallback."""
    renderer = getattr(tokenizer, "apply_chat_template", None)
    if renderer is not None:
        try:
            ids = renderer(list(messages), tokenize=True, add_generation_prompt=True)
            if not isinstance(ids, dict):
                return len(ids)
        except (TypeError, ValueError, AttributeError):
            pass
    text = "".join(f"<{m['role']}>\n{m['content']}\n" for m in messages) + "<assistant>\n"
    return _token_count(text, tokenizer)


def build_base_prompt(task: Mapping[str, Any]) -> list[dict[str, str]]:
    """Build A0 with the declared environment and the visible NdonnxEval starter code."""
    prompt = task.get("prompt", task.get("starting_code", ""))
    if not isinstance(prompt, str):
        raise TypeError("the visible prompt must be text")
    problem = task.get("problem", task.get("task", ""))
    if not isinstance(problem, str):
        raise TypeError("the visible task description must be text")
    if not problem.strip():
        problem = "Complete the Python function in the starter code below."
    user = (
        "Declared environment:\n"
        f"Python: {PYTHON_VERSION}\n"
        f"Library: ndonnx=={NDONNX_VERSION}\n\n"
        f"Task:\n{problem}\n\n"
        f"Starter code:\n```python\n{prompt}\n```"
    )
    return [
        {"role": "system", "content": conversation.SYSTEM},
        {"role": "user", "content": user},
    ]


def build_context_prompt(
    base_messages: Sequence[Mapping[str, str]], selected: Sequence[Mapping[str, Any]]
) -> list[dict[str, str]]:
    """Apply the GitChameleon context header and block format without changing the base message."""
    messages = [dict(message) for message in base_messages]
    if not selected:
        return messages
    blocks = [
        u_core.CONTEXT_BLOCK.format(
            i=index,
            k=len(selected),
            snippet=str(unit["text"]),
            source=str(unit["source"]),
        )
        for index, unit in enumerate(selected, start=1)
    ]
    messages[1]["content"] = (
        u_core.CONTEXT_HEADER + "\n\n".join(blocks) + "\n\n" + messages[1]["content"]
    )
    return messages


def _safe_extract(archive: tarfile.TarFile, destination: Path) -> None:
    """Extract only regular files below *destination*, rejecting links and traversal."""
    root = destination.resolve()
    for member in archive.getmembers():
        if not member.isfile():
            continue
        target = (destination / member.name).resolve()
        if root != target and root not in target.parents:
            raise ValueError("the U input archive contains an unsafe path")
        target.parent.mkdir(parents=True, exist_ok=True)
        source = archive.extractfile(member)
        if source is None:
            continue
        with source, target.open("wb") as output:
            while True:
                chunk = source.read(1 << 20)
                if not chunk:
                    break
                output.write(chunk)


def _find_member(root: Path, kind: str, key: str) -> Path:
    suffix = f"{kind}/{key}.jsonl.gz" if kind == "corpus" else f"{kind}/{key}"
    matches = [path for path in root.rglob("*") if str(path).endswith(suffix)]
    if kind != "corpus":
        matches = [path for path in root.rglob(key) if path.is_dir() and path.parent.name == "index"]
    if len(matches) != 1:
        raise ValueError(f"could not identify the archived {kind} input for {key}")
    return matches[0]


def reconstruct_u_donor_pools(
    u_inputs: str | os.PathLike[str],
    dataset_jsonl: Any,
    retrieval_d: Any,
    tokenizer: Any,
    *,
    work_dir: str | os.PathLike[str] | None = None,
    expected_rows: int = 184,
    pinned_revision: str = GC_REVISION,
    expected_dataset_sha256: str | None = None,
    index_loader: Callable[[Path, int], Any] = u_core.load_index,
) -> dict[str, dict]:
    """Reproduce the GitChameleon top-three units and top-50 donor pools.

    The archive contains only documentation corpora and BM25 indexes.  The pinned
    GitChameleon JSONL supplies visible query fields, never solutions or tests.
    Every reconstructed top-three unit is checked against the committed public
    ``retrieval_d.jsonl`` before its task becomes a donor.

    ``expected_rows`` and ``index_loader`` are injectable for small offline tests;
    production uses the frozen 184-row roster and :func:`u_core.load_index`.
    """
    if pinned_revision not in (GC_REVISION, GC_REVISION[:7]):
        raise ValueError("GitChameleon must be pinned at 3a1b604")
    retrieval = _jsonl(retrieval_d)
    if len(retrieval) != expected_rows:
        raise ValueError(f"expected {expected_rows} U retrieval rows, found {len(retrieval)}")
    if len({str(row["task_id"]) for row in retrieval}) != len(retrieval):
        raise ValueError("U retrieval task ids are not unique")

    dataset_path = Path(dataset_jsonl) if isinstance(dataset_jsonl, (str, os.PathLike)) else None
    if expected_dataset_sha256 is not None:
        if dataset_path is None:
            raise ValueError("a dataset path is required when checking its SHA-256")
        if hashlib.sha256(dataset_path.read_bytes()).hexdigest() != expected_dataset_sha256:
            raise ValueError("the pinned GitChameleon dataset has the wrong SHA-256")
    dataset_rows = _jsonl(dataset_jsonl)
    examples = {str(row["example_id"]): row for row in dataset_rows}
    by_environment: dict[str, list[dict]] = {}
    for row in retrieval:
        by_environment.setdefault(str(row["environment_key"]), []).append(row)

    parent = Path(work_dir) if work_dir is not None else None
    if parent is not None:
        parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="ndonnx-u-inputs-", dir=parent) as temporary:
        root = Path(temporary)
        with tarfile.open(u_inputs, "r:gz") as archive:
            _safe_extract(archive, root)
        result: dict[str, dict] = {}
        for key in sorted(by_environment):
            corpus_path = _find_member(root, "corpus", key)
            with gzip.open(corpus_path, "rt", encoding="utf-8") as stream:
                units = [json.loads(line) for line in stream if line.strip()]
            texts, passages = u_core.corpus_passages(units)
            bodies = [u_core.unit_body(units[u])[start:end] for u, start, end in passages]
            index = index_loader(_find_member(root, "index", key), len(texts))
            for public_row in by_environment[key]:
                identifier = str(public_row["task_id"])
                example_id = str(public_row.get("example_id", identifier.rsplit("/", 1)[-1]))
                if example_id not in examples:
                    raise ValueError(f"visible GitChameleon row {example_id} is missing")
                example = examples[example_id]
                query = str(example.get("problem", "")) + "\n" + str(example.get("starting_code", ""))
                ranked = index.ranked(query, u_core.CANDIDATES)
                kept, skipped = u_core.select_units(ranked, bodies, TOP_K)
                pool, _ = u_core.select_units(ranked, bodies, u_core.CANDIDATES)
                if kept != pool[: len(kept)]:
                    raise AssertionError("U's top-three units are not a prefix of its donor pool")
                expected_units = public_row.get("units", [])
                if len(kept) != len(expected_units) or skipped != public_row.get("duplicates_skipped", skipped):
                    raise ValueError(f"top-three retrieval cross-check failed for {identifier}")
                scores = dict(ranked)

                def passage_record(number: int, *, full: bool) -> dict:
                    unit_index, start, end = passages[number]
                    unit = units[unit_index]
                    text, full_count, kept_count = diagnostic_b.cut(texts[number], tokenizer, UNIT_TOKENS)
                    record = {
                        "name": unit["q"],
                        "kind": unit.get("k"),
                        "start": start,
                        "end": end,
                        "score": round(scores.get(number, 0.0), 4),
                        "tokens_full": full_count,
                        "tokens_kept": kept_count,
                        "text_sha256": sha256_text(text),
                        "text": text,
                        "source": u_core.source_label(
                            str(public_row["library"]), str(public_row["version"]), str(unit["q"])
                        ),
                    }
                    if full:
                        record["full_text"] = texts[number]
                    return record

                top = [passage_record(number, full=True) for number in kept]
                for actual, expected in zip(top, expected_units):
                    for field in ("name", "kind", "start", "end", "score", "tokens_full", "tokens_kept", "text_sha256"):
                        if field in expected and actual[field] != expected[field]:
                            raise ValueError(f"top-three retrieval cross-check failed for {identifier}: {field}")
                result[identifier] = {
                    "task_id": identifier,
                    "group_id": public_row.get("group_id"),
                    "environment_key": key,
                    "library": public_row.get("library"),
                    "version": public_row.get("version"),
                    "units": top,
                    "pool": [passage_record(number, full=True) for number in pool],
                }
        if len(result) != expected_rows:
            raise ValueError("the reconstructed donor roster is incomplete")
        return result


def _selected(selection: Any) -> list[dict]:
    if selection is None:
        return []
    if isinstance(selection, (list, tuple)):
        return [dict(row) for row in selection]
    for key in ("selected", "selected_passages", "units", "passages"):
        if key in selection:
            value = selection[key]
            return [dict(row) for row in value]
    raise TypeError("a passage selection must be a sequence or contain selected passages")


def _normalise_pools(pools: Mapping[str, Any] | None) -> dict[str, dict]:
    normalised: dict[str, dict] = {}
    for donor, value in (pools or {}).items():
        if isinstance(value, (list, tuple)):
            value = {"pool": value}
        record = dict(value)
        pool = record.get("pool", record.get("donor_pool", record.get("units", [])))
        rows = []
        for item in pool:
            if isinstance(item, str):
                item = {"full_text": item, "text": item, "name": "", "source": str(donor)}
            row = dict(item)
            full_text = row.get("full_text", row.get("text", ""))
            row["full_text"] = str(full_text)
            row.setdefault("text", str(full_text))
            row.setdefault("source", f"{record.get('library', 'unknown')} {record.get('version', '')} installed documentation, {row.get('name', '')}")
            rows.append(row)
        record["pool"] = rows
        normalised[str(donor)] = record
    return normalised


def _is_ndonnx_pool(record: Mapping[str, Any]) -> bool:
    if str(record.get("library", "")).casefold().replace("_", "-") == "ndonnx":
        return True
    return any(
        str(row.get("source", "")).casefold().startswith("ndonnx ")
        or str(row.get("name", row.get("q", ""))).casefold() == "ndonnx"
        or str(row.get("name", row.get("q", ""))).casefold().startswith("ndonnx.")
        for row in record.get("pool", [])
    )


def _cross_library_placebo(
    identifier: str,
    real_lengths: Sequence[int],
    group_id: Any,
    pools: Mapping[str, Mapping[str, Any]],
    tokenizer: Any,
    order_key: str,
) -> dict:
    donors = []
    for donor, record in pools.items():
        if _is_ndonnx_pool(record):
            continue
        if group_id is not None and record.get("group_id") is not None and record.get("group_id") == group_id:
            continue
        donors.append(donor)
    pool_texts = {donor: [row["full_text"] for row in pools[donor]["pool"]] for donor in donors}
    pool_lengths = {
        donor: [_token_count(text, tokenizer) for text in texts]
        for donor, texts in pool_texts.items()
    }
    # Prefixing the id passed to the donor search gives each arm an independent,
    # deterministic donor order while retaining the search algorithm unchanged.
    choice = u_core.placebo_from_pool(
        order_key + identifier,
        list(real_lengths),
        donors,
        pool_texts,
        pool_lengths,
        tokenizer,
        seed=SEED,
    )
    if not choice.get("exact", False) or choice.get("donor") is None:
        # Require a match within tolerance; do not fall back to the closest donor.
        return {
            "placebo_matched": False,
            "donor": None,
            "units": [],
            "lengths": [],
            "positions": [],
            "shortfall_tokens": int(choice.get("shortfall_tokens", sum(real_lengths))),
        }
    donor = str(choice["donor"])
    pool = pools[donor]["pool"]
    selected = []
    for text, position, full_length in zip(choice["units"], choice["positions"], choice["lengths"]):
        source = pool[position]
        selected.append({
            "name": source.get("name", ""),
            "text": text,
            "source": source.get("source", donor),
            "tokens_full": _token_count(source["full_text"], tokenizer),
            "tokens_kept": full_length,
            "donor_task_id": donor,
            "donor_passage_id": position,
        })
    return {
        "placebo_matched": True,
        "donor": donor,
        "units": selected,
        "lengths": list(choice["lengths"]),
        "positions": list(choice["positions"]),
        "shortfall_tokens": 0,
    }


def _body_overlap(body: str, selected_texts: Iterable[str]) -> bool:
    candidate = body.strip()
    if not candidate:
        return False
    for selected in selected_texts:
        other = selected.strip()
        if candidate == other or (other and (candidate in other or other in candidate)):
            return True
    return False


def _full_passage_text(
    passages: Sequence[Any], bodies: Sequence[str], units: Sequence[Mapping[str, Any]], number: int
) -> str:
    passage = passages[number]
    if isinstance(passage, dict):
        return str(passage.get("text", passage.get("full_text", bodies[number])))
    unit_index, start, end = passage
    return u_core.passage_text(dict(units[int(unit_index)]), int(start), int(end))


def _same_library_placebo(
    identifier: str,
    real: Sequence[Mapping[str, Any]],
    matched_unit_indices: set[int],
    passages: Sequence[Any],
    bodies: Sequence[str],
    tokenizer: Any,
    units: Sequence[Mapping[str, Any]],
) -> dict:
    wanted = [int(row["tokens_kept"]) for row in real]
    if not wanted:
        return {"placebo_matched": True, "donor": None, "units": [], "lengths": [], "positions": []}
    real_texts = [str(row.get("text", "")) for row in real]
    used_passages: set[int] = set()
    used_texts: set[str] = set()
    selected: list[dict | None] = [None] * len(wanted)
    for position, length in enumerate(wanted):
        candidates = [
            number
            for number, passage in enumerate(passages)
            if int(passage[0] if not isinstance(passage, dict) else passage.get("unit_index", passage.get("unit")))
            not in matched_unit_indices
            and number not in used_passages
            and not _body_overlap(str(bodies[number]), real_texts)
        ]
        candidates.sort(key=lambda number: sha256_text(f"{SEED}:{identifier}:{position}:{number}"))
        for number in candidates:
            unit_index = int(passages[number][0] if not isinstance(passages[number], dict) else passages[number].get("unit_index", passages[number].get("unit")))
            full_text = _full_passage_text(passages, bodies, units, number)
            text, count = u_core.cut_to_tokens(full_text, length, tokenizer)
            if count != length or not text or text in used_texts or _body_overlap(text, real_texts):
                continue
            selected[position] = {
                "name": "",
                "passage_id": number,
                "unit_index": unit_index,
                "text": text,
                "tokens_full": _token_count(full_text, tokenizer),
                "tokens_kept": count,
                "source": f"ndonnx {NDONNX_VERSION} installed documentation, unrelated passage",
                "score": 0.0,
                "tier": "same_library_placebo",
            }
            used_passages.add(number)
            used_texts.add(text)
            break
        if selected[position] is None:
            return {"placebo_matched": False, "donor": None, "units": [], "lengths": [], "positions": []}
    return {
        "placebo_matched": True,
        "donor": "ndonnx-unrelated",
        "units": [row for row in selected if row is not None],
        "lengths": wanted,
        "positions": [row["passage_id"] for row in selected if row is not None],
    }


def _signature_parameters(signature: str) -> list[str]:
    text = " ".join(signature.split()).strip()
    try:
        if text.startswith("("):
            node = ast_parse_arguments(text)
        else:
            tree = ast.parse(text if text.startswith(("def ", "async def ")) else "def _f" + text)
            function = next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
            node = function.args
        return [argument.arg for argument in [*node.posonlyargs, *node.args, *node.kwonlyargs] if argument.arg not in ("self", "cls")] + [
            argument.arg for argument in (node.vararg, node.kwarg) if argument is not None
        ]
    except (SyntaxError, ValueError, StopIteration):
        return []


def ast_parse_arguments(signature: str):
    """Parse a parenthesised signature without importing or executing library code."""
    import ast

    tree = ast.parse("def _f" + signature + ":\n pass")
    return tree.body[0].args


def build_recall_probe(
    units: Sequence[Mapping[str, Any]], seed: int = SEED, n: int = RECALL_PROBE_SIZE
) -> dict[str, Any]:
    """Sample a deterministic, kind-stratified blind signature recall probe.

    Prompts name the API but never reveal its signature.  Ground truth is returned
    separately and must stay private.  Fewer than ``n`` eligible units simply give
    a smaller probe; duplicates by qualified name are removed before sampling.
    """
    if n < 0:
        raise ValueError("probe size cannot be negative")
    eligible: dict[str, dict] = {}
    for unit in units:
        name = str(unit.get("q", ""))
        signature = str(unit.get("s", "") or "")
        kind = str(unit.get("k", "")).casefold()
        if not name or not signature.strip() or kind not in ("function", "class", "method"):
            continue
        eligible.setdefault(name, {
            "qualified_name": name,
            "signature": signature,
            "parameter_names": _signature_parameters(signature),
            "kind": kind,
        })
    strata = {
        kind: sorted(
            (row for row in eligible.values() if row["kind"] == kind),
            key=lambda row: sha256_text(f"{seed}:recall:{row['qualified_name']}"),
        )
        for kind in ("function", "class", "method")
    }
    chosen = []
    while len(chosen) < min(n, len(eligible)):
        added = False
        for kind in ("function", "class", "method"):
            if strata[kind] and len(chosen) < n:
                chosen.append(strata[kind].pop(0))
                added = True
        if not added:
            break
    prompts, ground_truth = [], []
    for index, row in enumerate(chosen):
        probe_id = f"recall-{index:03d}"
        user = (
            f"For ndonnx {NDONNX_VERSION} API `{row['qualified_name']}`, give its exact Python "
            "signature as one def or class declaration and a one-sentence description. "
            "If you do not know, say UNKNOWN. Do not invent parameters."
        )
        prompts.append({
            "probe_id": probe_id,
            "kind": row["kind"],
            "messages": [
                {"role": "system", "content": conversation.SYSTEM},
                {"role": "user", "content": user},
            ],
        })
        ground_truth.append({"probe_id": probe_id, **row})
    return {"size": len(prompts), "prompts": prompts, "ground_truth": ground_truth}


def _scores_for(scores_by_task: Any, identifier: str) -> Mapping[int, float]:
    value = scores_by_task.get(identifier, {}) if isinstance(scores_by_task, Mapping) else {}
    if isinstance(value, Mapping) and "scores" in value:
        value = value["scores"]
    return {int(key): float(score) for key, score in dict(value or {}).items()}


def _visible_d_passages(
    passages: Sequence[Any], bodies: Sequence[str], scores: Mapping[int, float], tokenizer: Any,
    units: Sequence[Mapping[str, Any]],
) -> list[dict]:
    ranked = sorted(scores.items(), key=lambda item: (-item[1], item[0]))
    kept, _ = u_core.select_units(ranked, list(bodies), TOP_K)
    rows = []
    for number in kept:
        unit_index = int(passages[number][0] if not isinstance(passages[number], dict) else passages[number].get("unit_index", passages[number].get("unit")))
        full_text = _full_passage_text(passages, bodies, units, number)
        text, full_count, kept_count = diagnostic_b.cut(full_text, tokenizer, UNIT_TOKENS)
        unit = units[unit_index]
        rows.append({
            "name": unit["q"], "passage_id": number, "text": text,
            "tokens_full": full_count, "tokens_kept": kept_count,
            "score": scores.get(number, 0.0), "tier": "visible_retrieval",
            "source": u_core.source_label("ndonnx", NDONNX_VERSION, str(unit["q"])),
        })
    return rows


def prepare_experiment(
    tasks: Sequence[Mapping[str, Any]],
    units: Sequence[Mapping[str, Any]],
    passages: Sequence[Any],
    bodies: Sequence[str],
    scores_by_task: Mapping[str, Mapping[int, float]],
    tokenizer: Any,
    *,
    donor_pools: Mapping[str, Any] | None = None,
    d_by_task: Mapping[str, Any] | Callable[[Mapping[str, Any], Any], Any] | None = None,
    models: Sequence[str] = MODELS,
    families: Mapping[str, str] | None = None,
    recall_probe_size: int = RECALL_PROBE_SIZE,
) -> dict[str, Any]:
    """Prepare all eight arms and the recall probe without external services.

    ``tokenizer`` may be one tokenizer or a ``{model: tokenizer}`` mapping.  D
    passages can be supplied directly (the usual evaluator input), or are computed
    from the visible-query BM25 scores.  Donor pools may be prebuilt, avoiding any
    archive, dataset, or HuggingFace access in tests.
    """
    unit_list = [dict(unit) for unit in units]
    pools = _normalise_pools(donor_pools)
    tokenizers = tokenizer if isinstance(tokenizer, Mapping) else {model: tokenizer for model in models}
    if any(model not in tokenizers for model in models):
        raise ValueError("a tokenizer is required for every model")
    active = [dict(task) for task in tasks if task.get("eligible", True)]
    family_map = {
        task_id(task): str((families or {}).get(task_id(task), task.get("family", task.get("prompt_family", task_id(task)))))
        for task in active
    }
    task_calls: dict[str, list[str]] = {}
    private_tasks: list[dict] = []
    prompt_records: list[dict] = []
    prompt_index: dict[tuple[str, str, str], dict] = {}
    cells: list[dict] = []
    public_counts: dict[str, Any] = {
        "tasks": len(tasks),
        "eligible": len(active),
        "parseable": 0,
        "unparseable": 0,
        "tasks_with_resolved_calls": 0,
        "resolved_calls": 0,
        "unresolved_receivers": 0,
        "unmatched_calls": 0,
        "matched_calls": 0,
        "truncated": 0,
        "survived_in_prompt": 0,
        "shortened_only": 0,
        "fallback_to_A0": {arm: 0 for arm in ARMS},
        "unmatched_placebo": {arm: 0 for arm in ARMS},
        "identical_prompt_reuse": {model: 0 for model in models},
        "physical_prompts": {model: 0 for model in models},
    }

    for task in active:
        identifier = task_id(task)
        prompt_code = str(task.get("prompt", task.get("starting_code", "")))
        reference = str(task.get("canonical_solution", task.get("reference_body", "")))
        extraction = extract_target_calls(prompt_code, reference)
        matched = match_calls_to_corpus(extraction["calls"], unit_list)
        task_calls[identifier] = list(extraction["calls"])
        public_counts["parseable" if extraction["parseable"] else "unparseable"] += 1
        public_counts["tasks_with_resolved_calls"] += bool(extraction["calls"])
        public_counts["resolved_calls"] += extraction["call_count"]
        public_counts["unresolved_receivers"] += extraction["unresolved_receivers"]
        matched_by_name = matched.get("matched_by_name", matched)
        public_counts["matched_calls"] += sum(
            bool(record.get("unit_indices", record.get("units", [])))
            for record in matched_by_name.values()
        )
        public_counts["unmatched_calls"] += sum(
            not bool(record.get("unit_indices", record.get("units", [])))
            for record in matched_by_name.values()
        )
        public_counts["shortened_only"] += bool(matched.get("shortened_only"))
        private_task = {
            "task_id": identifier,
            "family": family_map[identifier],
            "extraction": extraction,
            "matching": matched,
            "cells": {},
        }

        for model in models:
            tok = tokenizers[model]
            scores = _scores_for(scores_by_task, identifier)
            common = dict(
                matched_by_name=matched_by_name,
                passages=passages,
                bodies=bodies,
                scores=scores,
                max_total_tokens=TOTAL_CONTEXT_TOKENS,
                unit_token_limit=UNIT_TOKENS,
                tokenizer=tok,
                units=unit_list,
            )
            selection_o = select_reference_passages(max_units=TOP_K, **common)
            selection_all = select_reference_passages(max_units=None, **common)
            real_o, real_all = _selected(selection_o), _selected(selection_all)
            public_counts["truncated"] += bool(selection_all.get("truncated_by_budget"))
            public_counts["survived_in_prompt"] += bool(real_all)
            if d_by_task is None:
                real_d = _visible_d_passages(passages, bodies, scores, tok, unit_list)
            elif callable(d_by_task):
                real_d = _selected(d_by_task(task, tok))
            else:
                supplied = d_by_task.get(identifier, [])
                if isinstance(supplied, Mapping) and model in supplied:
                    supplied = supplied[model]
                real_d = _selected(supplied)

            matched_indices = {
                int(index)
                for record in matched_by_name.values()
                for index in record.get("unit_indices", record.get("units", []))
            }
            placebo_specs = {
                "P": _cross_library_placebo(identifier, [int(row["tokens_kept"]) for row in real_d], task.get("group_id"), pools, tok, "P:") if real_d else None,
                "OP": _cross_library_placebo(identifier, [int(row["tokens_kept"]) for row in real_o], task.get("group_id"), pools, tok, "OP:") if real_o else None,
                "OP_all": _cross_library_placebo(identifier, [int(row["tokens_kept"]) for row in real_all], task.get("group_id"), pools, tok, "OP_all:") if real_all else None,
                "OP_same": _same_library_placebo(identifier, real_all, matched_indices, passages, bodies, tok, unit_list) if real_all else None,
            }
            base = build_base_prompt(task)

            def intern(arm: str, messages: list[dict[str, str]]) -> dict:
                digest = sha256_text(canonical_json(messages))
                key = (model, identifier, digest)
                reused = key in prompt_index
                if reused:
                    record = prompt_index[key]
                    record["arms"].append(arm)
                    public_counts["identical_prompt_reuse"][model] += 1
                else:
                    record = {
                        "model": model,
                        "task_id": identifier,
                        "prompt_hash": digest,
                        "kind": "task",
                        "arms": [arm],
                        "messages": messages,
                        "prompt_tokens": prompt_token_count(messages, tok),
                    }
                    prompt_index[key] = record
                    prompt_records.append(record)
                    public_counts["physical_prompts"][model] += 1
                cell = {
                    "task_id": identifier,
                    "family": family_map[identifier],
                    "model": model,
                    "arm": arm,
                    "prompt_hash": digest,
                    "prompt_tokens": record["prompt_tokens"],
                    "generation": "reused" if reused else "physical",
                    "status": "ready",
                }
                if reused:
                    cell["reuse_of"] = record["arms"][0]
                cells.append(cell)
                private_task["cells"][f"{model}:{arm}"] = cell
                return cell

            intern("A0", base)
            real_by_arm = {"D": real_d, "O": real_o, "O_all": real_all}
            placebo_by_arm = {"P": "D", "OP": "O", "OP_all": "O_all", "OP_same": "O_all"}
            # Context arms with no selected documentation explicitly reuse A0.
            for arm, selected in real_by_arm.items():
                if not selected:
                    digest = sha256_text(canonical_json(base))
                    cell = {
                        "task_id": identifier, "family": family_map[identifier], "model": model,
                        "arm": arm, "prompt_hash": digest,
                        "prompt_tokens": prompt_index[(model, identifier, digest)]["prompt_tokens"],
                        "generation": "reused", "reuse_of": "A0", "status": "fallback_a0",
                    }
                    cells.append(cell)
                    private_task["cells"][f"{model}:{arm}"] = cell
                    prompt_index[(model, identifier, digest)]["arms"].append(arm)
                    public_counts["fallback_to_A0"][arm] += 1
                    public_counts["identical_prompt_reuse"][model] += 1
                else:
                    intern(arm, build_context_prompt(base, selected))
            for placebo_arm, real_arm in placebo_by_arm.items():
                selected = real_by_arm[real_arm]
                choice = placebo_specs[placebo_arm]
                if not selected:
                    digest = sha256_text(canonical_json(base))
                    cell = {
                        "task_id": identifier, "family": family_map[identifier], "model": model,
                        "arm": placebo_arm, "prompt_hash": digest,
                        "prompt_tokens": prompt_index[(model, identifier, digest)]["prompt_tokens"],
                        "generation": "reused", "reuse_of": "A0", "status": "fallback_a0",
                    }
                    cells.append(cell)
                    private_task["cells"][f"{model}:{placebo_arm}"] = cell
                    prompt_index[(model, identifier, digest)]["arms"].append(placebo_arm)
                    public_counts["fallback_to_A0"][placebo_arm] += 1
                    public_counts["identical_prompt_reuse"][model] += 1
                elif not choice or not choice["placebo_matched"]:
                    cell = {
                        "task_id": identifier, "family": family_map[identifier], "model": model,
                        "arm": placebo_arm, "prompt_hash": None, "prompt_tokens": None,
                        "generation": "none", "status": "unmatched_placebo",
                        "placebo_matched": False,
                    }
                    cells.append(cell)
                    private_task["cells"][f"{model}:{placebo_arm}"] = cell
                    public_counts["unmatched_placebo"][placebo_arm] += 1
                else:
                    cell = intern(placebo_arm, build_context_prompt(base, choice["units"]))
                    cell["placebo_matched"] = True
                    private_task["placebo_" + placebo_arm] = choice
        private_tasks.append(private_task)

    dependence, components = shared_api_dependence(task_calls, family_map)
    public_counts["shared_api_dependence"] = dependence
    recall = build_recall_probe(unit_list, n=recall_probe_size)
    for model in models:
        tok = tokenizers[model]
        for probe in recall["prompts"]:
            digest = sha256_text(canonical_json(probe["messages"]))
            prompt_records.append({
                "model": model, "task_id": None, "probe_id": probe["probe_id"],
                "prompt_hash": digest, "kind": "recall_probe", "arms": [],
                "messages": probe["messages"],
                "prompt_tokens": prompt_token_count(probe["messages"], tok),
            })
            public_counts["physical_prompts"][model] += 1
    public_counts["recall_probe"] = {
        "size": recall["size"],
        "by_kind": {kind: sum(row["kind"] == kind for row in recall["ground_truth"]) for kind in ("function", "class", "method")},
    }
    fresh_feasibility.assert_count_only(public_counts)
    private = {
        "seed": SEED,
        "tasks": private_tasks,
        "cells": cells,
        "families": family_map,
        "task_to_api_component": components,
        "recall_ground_truth": recall["ground_truth"],
    }
    return {"public": public_counts, "private": private, "prompts": prompt_records}


# A concise library alias for callers; the CLI subcommand has the same name.
prepare = prepare_experiment


def _load_tokenizer(path: str):
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(path, local_files_only=True)


def _read_work(work: Path) -> dict[str, Any]:
    tasks = _jsonl(work / "tasks.jsonl")
    units = _jsonl(work / "units.jsonl")
    passages = _json(work / "passages.json")
    bodies = _json(work / "bodies.json")
    scores = _json(work / "scores.json")
    families_path = work / "families.json"
    families = _json(families_path) if families_path.exists() else None
    return {"tasks": tasks, "units": units, "passages": passages, "bodies": bodies,
            "scores_by_task": scores, "families": families}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare", help="build prompts and private preparation records")
    prep.add_argument("--work", required=True, type=Path)
    prep.add_argument("--u-inputs", type=Path)
    prep.add_argument("--out-public", required=True, type=Path)
    prep.add_argument("--out-private", required=True, type=Path)
    prep.add_argument("--out-prompts", required=True, type=Path)
    prep.add_argument("--tokenizer-path")
    args = parser.parse_args(argv)
    if args.command != "prepare":
        raise AssertionError(args.command)
    data = _read_work(args.work)
    tokenizer = _load_tokenizer(args.tokenizer_path) if args.tokenizer_path else None
    if tokenizer is None:
        raise SystemExit("prepare requires --tokenizer-path (library callers may inject one)")
    pools_path = args.work / "donor_pools.json"
    if pools_path.exists():
        pools = _json(pools_path)
    elif args.u_inputs:
        pools = reconstruct_u_donor_pools(
            args.u_inputs,
            args.work / "dataset.jsonl",
            args.work / "retrieval_d.jsonl",
            tokenizer,
            work_dir=args.work,
        )
    else:
        pools = {}
    d_path = args.work / "d_by_task.json"
    result = prepare_experiment(
        **data,
        tokenizer=tokenizer,
        donor_pools=pools,
        d_by_task=_json(d_path) if d_path.exists() else None,
    )
    for path, value in ((args.out_public, result["public"]), (args.out_private, result["private"])):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)
    args.out_prompts.write_text(
        "".join(json.dumps(row, sort_keys=True, ensure_ascii=False) + "\n" for row in result["prompts"]),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(main())
