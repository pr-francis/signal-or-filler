"""Candidate assembly, hidden scoring, recall scoring, and paired analysis.

Container execution is isolated behind :func:`fresh_feasibility.container_run` and
is injectable for tests.  The statistical analysis is descriptive: exact McNemar
p-values are exploratory, while bootstrap intervals are reported separately for
three explicit dependence models.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter
import hashlib
import json
import math
import os
from pathlib import Path
import re
import statistics
from typing import Any, Callable, Iterable, Mapping, Sequence

import numpy as np

from adaptcode.evaluation import conversation
from adaptcode.evaluation import stats as paired_stats
from analysis.ndonnxeval import fresh_feasibility
from analysis.ndonnxeval.experiment import ARMS, MODELS
from analysis.ndonnxeval.experiment.prepare import canonical_json, sha256_text, task_id

CONTRASTS = (
    "D-P",
    "D-A0",
    "O-OP",
    "O-A0",
    "O_all-OP_all",
    "O_all-OP_same",
    "O_all-A0",
    "O_all-O",
)

# The first four labels are evaluator's Section 9c wording, unchanged.
CONTRAST_LABELS = {
    "D-P": "Prespecified supplementary content check, labelled underpowered in advance.",
    "D-A0": "Descriptive net change from adding one-call retrieved documentation versus no context.",
    "O-OP": "Reference-assisted positive-control diagnostic: selected content versus its matched filler.",
    "O-A0": "Reference-assisted diagnostic versus no context; neither a deployable gain nor an upper bound.",
    "O_all-OP_all": "Reference-assisted all-name positive-control diagnostic: selected content versus its matched filler.",
    "O_all-OP_same": "Reference-assisted same-library diagnostic: selected content versus unrelated matched filler.",
    "O_all-A0": "Reference-assisted all-name diagnostic versus no context; neither a deployable gain nor an upper bound.",
    "O_all-O": "Descriptive comparison of all-name coverage with the three-unit reference-assisted diagnostic.",
}


def _top_level_functions(code: str) -> list[str]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return re.findall(r"(?m)^(?:async[ \t]+)?def[ \t]+([A-Za-z_]\w*)[ \t]*\(", code)
    return [node.name for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))]


def assemble_candidate_module(prompt_code: str, raw_response: str) -> tuple[str, str | None, str]:
    """Extract an answer and assemble the complete module used by hidden scoring.

    A response that already supplies any required top-level target function is a
    complete module.  Otherwise it is treated as the reference/body completion and
    appended to the visible starter exactly once.  Extraction failures preserve
    the raw answer, following :func:`conversation.accepted_module`.
    """
    extracted, extraction_error = conversation.accepted_module(raw_response)
    targets = _top_level_functions(prompt_code)
    if not targets:
        raise ValueError("the visible prompt declares no top-level target function")
    try:
        extracted_tree = ast.parse(extracted)
    except SyntaxError:
        extracted_targets: set[str] = set()
    else:
        extracted_targets = {
            node.name for node in extracted_tree.body
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
    if any(target in extracted_targets for target in targets):
        return extracted, extraction_error, "complete_module"
    return prompt_code + "\n" + extracted, extraction_error, "body_completion"


def _read_json_or_jsonl(source: Any) -> Any:
    if isinstance(source, (str, os.PathLike)):
        text = Path(source).read_text(encoding="utf-8")
        if str(source).endswith(".jsonl"):
            return [json.loads(line) for line in text.splitlines() if line.strip()]
        return json.loads(text)
    return source


def _verify_manifest(manifest: Any, expected_sha256: str | None) -> tuple[Any, str]:
    """Read and authenticate the merge manifest before any hidden test is read."""
    if manifest is None:
        raise ValueError("the committed answer merge manifest is required")
    if isinstance(manifest, (str, os.PathLike)):
        raw = Path(manifest).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        expected = expected_sha256
        value = json.loads(raw.decode("utf-8"))
        if expected is None:
            expected = value.get("manifest_sha256", value.get("sha256")) if isinstance(value, dict) else None
        if not expected or actual != expected:
            raise ValueError("the answer merge manifest SHA-256 does not match")
        return value, actual
    value = dict(manifest)
    embedded = value.get("manifest_sha256", value.get("sha256"))
    expected = expected_sha256 or embedded
    if not expected:
        raise ValueError("an expected answer merge manifest SHA-256 is required")
    if embedded and embedded != expected:
        raise ValueError("conflicting answer merge manifest hashes")
    payload = {key: item for key, item in value.items() if key not in ("manifest_sha256", "sha256")}
    actual = sha256_text(canonical_json(payload))
    if actual != expected:
        raise ValueError("the answer merge manifest SHA-256 does not match")
    return value, actual


def _candidate_job(module: str, task: Mapping[str, Any], test_text: str, nd: Mapping[str, Any]):
    """Replace prompt+reference by the candidate, preserving the field-map test assembly."""
    planned, target = fresh_feasibility.ndonnx_assembly_plan(dict(nd), task_id(task))
    visible_field = nd.get("visible_prompt_fields", ["prompt"])[0]
    reference_field = nd.get("reference_field", "canonical_solution")
    files: dict[str, str] = {}
    test_lines: tuple[int, int] | None = None
    kind = "pytest"
    for name, parts in planned.items():
        contents: list[str] = []
        test_index = next((i for i, part in enumerate(parts) if part.get("test") is True), None)
        inserted = fresh_feasibility.inserted_test(parts[test_index], test_text) if test_index is not None else ""
        index = 0
        replaced = False
        while index < len(parts):
            part = parts[index]
            if part.get("test") is True:
                contents.append(inserted)
                index += 1
                continue
            # The committed NdonnxEval map has prompt, literal newline, reference.
            # Replace that complete sequence, rather than adding a second starter.
            if (
                part.get("field") == visible_field
                and index + 2 < len(parts)
                and parts[index + 1].get("literal") == "\n"
                and parts[index + 2].get("field") == reference_field
            ):
                contents.append(module)
                replaced = True
                index += 3
                continue
            if "field" in part:
                field = part["field"]
                if field in (visible_field, reference_field):
                    if not replaced:
                        contents.append(module)
                        replaced = True
                else:
                    contents.append(str(task.get(field, "")))
            elif "literal" in part:
                contents.append(str(part["literal"]))
            index += 1
        if test_index is not None:
            # Compute the same zero-based, half-open source attribution interval
            # as fresh_feasibility.assemble, from exact assembled source bytes.
            prefix_parts: list[str] = []
            # Locate the inserted object in the contents just built.  There is one
            # test part in the frozen map, and its position is stable.
            position = 0
            part_position = 0
            while part_position < len(parts):
                part = parts[part_position]
                if part.get("test") is True:
                    break
                if part.get("field") == visible_field and part_position + 2 < len(parts) \
                        and parts[part_position + 1].get("literal") == "\n" \
                        and parts[part_position + 2].get("field") == reference_field:
                    part_position += 3
                else:
                    part_position += 1
                position += 1
            prefix_parts = contents[:position]
            prefix = "".join(prefix_parts)
            start = fresh_feasibility.source_line_breaks(prefix)
            test_lines = (start, start + fresh_feasibility.source_line_count(inserted))
        files[name] = "".join(contents)
    if test_lines is None:
        raise ValueError("the field map has no inserted test")
    return files, kind, target, test_lines


def _outcome(result: Any) -> tuple[str, dict]:
    if isinstance(result, bool):
        return ("pass" if result else "fail"), {"outcome": "pass" if result else "fail"}
    if isinstance(result, str):
        return result, {"outcome": result}
    if not isinstance(result, Mapping):
        return "infrastructure", {"outcome": "infrastructure"}
    outcome = str(result.get("outcome", ""))
    if not outcome and "passed" in result:
        outcome = "pass" if result["passed"] else "fail"
    if outcome not in ("pass", "fail", "timeout", "infrastructure"):
        outcome = "infrastructure"
    return outcome, dict(result)


def score_model_answers(
    answers: Any,
    tasks: Any,
    *,
    answer_merge_manifest: Any,
    expected_manifest_sha256: str | None = None,
    runner: Callable[..., Any] | None = None,
    image_id: str | None = None,
    field_map: Any = None,
    hidden_tests: Mapping[str, str] | str | os.PathLike[str] | None = None,
    max_attempts: int = 3,
) -> dict[str, Any]:
    """Assemble, deduplicate, and score all answer cells in fresh containers.

    Deduplication is by ``(task_id, assembled_module_sha256)`` across arms and
    models.  Only infrastructure unavailability is retried (three attempts in
    total); an ordinary failure, syntax error, wrong-language answer, or timeout
    receives exactly one execution.  A final infrastructure result is missing,
    not a failed answer.
    """
    # This authentication intentionally precedes reading tasks, tests or field-map
    # data.  In particular, a bad manifest can never trigger a container run.
    _manifest, manifest_sha256 = _verify_manifest(answer_merge_manifest, expected_manifest_sha256)
    if max_attempts != 3:
        raise ValueError("the protocol permits exactly three infrastructure attempts")
    answer_rows = _read_json_or_jsonl(answers)
    task_rows = _read_json_or_jsonl(tasks)
    if hidden_tests is not None and not isinstance(hidden_tests, Mapping):
        hidden_tests = _read_json_or_jsonl(hidden_tests)
    if isinstance(task_rows, Mapping):
        task_rows = list(task_rows.values())
    task_map = {task_id(task): dict(task) for task in task_rows}
    if field_map is None:
        field_map = fresh_feasibility.OUT / "field_map.json"
    fmap = _read_json_or_jsonl(field_map)
    nd = fmap["ndonnxeval"] if "ndonnxeval" in fmap else fmap
    run = runner or fresh_feasibility.container_run

    candidates: dict[tuple[str, str], dict] = {}
    cells: list[dict] = []
    for answer in answer_rows:
        identifier = str(answer.get("task_id", answer.get("id")))
        if identifier not in task_map:
            raise ValueError(f"answer refers to unknown task {identifier}")
        task = task_map[identifier]
        raw = answer.get("raw_response", answer.get("response", answer.get("module")))
        if answer.get("status") == "unmatched_placebo" or (
            answer.get("prompt_hash") is None and raw is None
        ):
            # An unmatched placebo never generated a prompt, so there is no
            # answer to assemble and no candidate to execute; the cell stays
            # missing rather than approximate or zeroed.  A row that carries a
            # raw answer is scored even if it omits prompt_hash.
            cells.append({
                "task_id": identifier,
                "family": str(answer.get("family", task.get("family", task.get("prompt_family", identifier)))),
                "model": str(answer["model"]),
                "arm": str(answer["arm"]),
                "assembled_module_sha256": None,
                "assembly_mode": None,
                "extraction_error": None,
                "prompt_hash": answer.get("prompt_hash"),
                "prompt_tokens": answer.get("prompt_tokens"),
                "generation": answer.get("generation", "physical"),
                "status": answer.get("status", "ready"),
                "outcome": "unmatched_placebo",
                "passed": None,
                "attempts": 0,
                "candidate_reused": False,
            })
            continue
        prompt = str(answer.get("prompt_code", task.get("prompt", task.get("starting_code", ""))))
        if not isinstance(raw, str):
            raise TypeError("every model answer must be text")
        module, extraction_error, mode = assemble_candidate_module(prompt, raw)
        digest = sha256_text(module)
        key = (identifier, digest)
        if key not in candidates:
            candidates[key] = {
                "task_id": identifier,
                "module": module,
                "module_sha256": digest,
                "mode": mode,
                "outcome": None,
                "attempts": [],
            }
        cell = {
            "task_id": identifier,
            "family": str(answer.get("family", task.get("family", task.get("prompt_family", identifier)))),
            "model": str(answer["model"]),
            "arm": str(answer["arm"]),
            "assembled_module_sha256": digest,
            "assembly_mode": mode,
            "extraction_error": extraction_error,
            "prompt_hash": answer.get("prompt_hash"),
            "prompt_tokens": answer.get("prompt_tokens"),
            "generation": answer.get("generation", "physical"),
            "status": answer.get("status", "ready"),
        }
        cells.append(cell)

    for (identifier, digest), candidate in candidates.items():
        task = task_map[identifier]
        test_text = (hidden_tests or {}).get(identifier, task.get("test", task.get("test_text")))
        if not isinstance(test_text, str):
            raise ValueError(f"hidden test text is missing for {identifier}")
        files, kind, target, test_lines = _candidate_job(candidate["module"], task, test_text, nd)
        image = str(task.get("image_id") or image_id or "")
        if not image:
            raise ValueError("the calibrated NdonnxEval container image is required")
        attempts = []
        while len(attempts) < max_attempts:
            try:
                raw_result = run(image, files, kind, target, test_lines)
                outcome, receipt = _outcome(raw_result)
            except Exception as error:  # transport/runner unavailability only
                outcome, receipt = "infrastructure", {"outcome": "infrastructure", "error_type": type(error).__name__}
            attempts.append(receipt)
            if outcome != "infrastructure":
                break
        candidate["outcome"] = outcome
        candidate["attempts"] = attempts

    for cell in cells:
        if cell["assembled_module_sha256"] is None:
            # Unmatched placebo cells have no candidate; their outcome is fixed above.
            continue
        candidate = candidates[(cell["task_id"], cell["assembled_module_sha256"])]
        outcome = candidate["outcome"]
        cell.update({
            "outcome": outcome,
            "passed": True if outcome == "pass" else False if outcome in ("fail", "timeout") else None,
            "attempts": len(candidate["attempts"]),
            "candidate_reused": sum(
                other["task_id"] == cell["task_id"]
                and other["assembled_module_sha256"] == cell["assembled_module_sha256"]
                for other in cells
            ) > 1,
        })
    public = {
        "answer_cells": len(cells),
        "distinct_candidates": len(candidates),
        "reused_candidate_cells": len(cells) - len(candidates),
        "outcomes": {name: sum(candidate["outcome"] == name for candidate in candidates.values())
                     for name in ("pass", "fail", "timeout", "infrastructure")},
        "retried_candidates": sum(len(candidate["attempts"]) > 1 for candidate in candidates.values()),
        "answer_merge_manifest_sha256": manifest_sha256,
        "assembly_modes": dict(sorted(Counter(candidate["mode"] for candidate in candidates.values()).items())),
    }
    fresh_feasibility.assert_count_only(public)
    return {"public": public, "cells": cells, "candidates": list(candidates.values())}


def _declaration(response: str):
    """Find and parse the first Python def declaration in a probe response."""
    match = re.search(r"(?m)^[ \t]*(?:async[ \t]+)?def[ \t]+[A-Za-z_]\w*[ \t]*\(", response)
    if not match:
        return None
    start = match.start()
    open_paren = response.find("(", start, match.end())
    depth = 0
    quote: str | None = None
    escaped = False
    close = None
    for index in range(open_paren, len(response)):
        char = response[index]
        if quote:
            if escaped:
                escaped = False
            elif char == "\\":
                escaped = True
            elif char == quote:
                quote = None
            continue
        if char in ("'", '"'):
            quote = char
        elif char == "(":
            depth += 1
        elif char == ")":
            depth -= 1
            if depth == 0:
                close = index
                break
    if close is None:
        return None
    colon = response.find(":", close)
    if colon < 0:
        return None
    source = response[start:colon + 1].strip() + "\n    pass"
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None
    return next((node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)


def _expected_declaration(signature: str):
    text = " ".join(signature.split()).strip()
    if text.startswith("("):
        text = "def _f" + text
    elif not text.startswith(("def ", "async def ")):
        # Corpus signatures occasionally omit the declaration keyword but include
        # the function name.
        text = "def " + text
    if not text.rstrip().endswith(":"):
        text += ":"
    try:
        tree = ast.parse(text + "\n    pass")
    except SyntaxError:
        return None
    return next((node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))), None)


def _parameter_names(node: ast.FunctionDef | ast.AsyncFunctionDef, *, drop_receiver: bool = False) -> list[str]:
    args = node.args
    names = [arg.arg for arg in [*args.posonlyargs, *args.args, *args.kwonlyargs]]
    names += [arg.arg for arg in (args.vararg, args.kwarg) if arg is not None]
    if drop_receiver and names and names[0] in ("self", "cls"):
        names = names[1:]
    return names


def _signature_equal(actual, expected, qualified_name: str, kind: str) -> bool:
    if actual is None or expected is None:
        return False
    expected_name = expected.name
    if expected_name != "_f" and actual.name != expected_name:
        return False
    # When the corpus stored only '(...)', still check a named method/function if
    # its qualified name provides an unambiguous final identifier.
    if expected_name == "_f" and qualified_name.rsplit(".", 1)[-1].isidentifier():
        wanted = qualified_name.rsplit(".", 1)[-1]
        if wanted != actual.name and not (kind == "class" and actual.name == "__init__"):
            return False
    actual_returns = ast.dump(actual.returns, include_attributes=False) if actual.returns else ""
    expected_returns = ast.dump(expected.returns, include_attributes=False) if expected.returns else ""
    return (
        ast.dump(actual.args, include_attributes=False) == ast.dump(expected.args, include_attributes=False)
        and actual_returns == expected_returns
    )


def _parameter_f1(actual: set[str], expected: set[str]) -> float:
    if not actual and not expected:
        return 1.0
    if not actual or not expected:
        return 0.0
    overlap = len(actual & expected)
    return 2.0 * overlap / (len(actual) + len(expected))


def _refusal(response: str, declaration: Any) -> bool:
    if declaration is not None:
        return False
    text = response.strip().casefold()
    return not text or any(phrase in text for phrase in (
        "unknown", "do not know", "don't know", "cannot determine", "can't determine",
        "not sure", "i refuse", "cannot provide", "can't provide",
    ))


def score_recall_probe(
    responses: Any,
    ground_truth: Sequence[Mapping[str, Any]] | Mapping[str, Mapping[str, Any]],
    *,
    installed_signatures: Mapping[str, str] | None = None,
    signature_resolver: Callable[[str], str] | None = None,
) -> dict[str, Any]:
    """Score blind signature recall against pinned installed-library signatures.

    ``ground_truth`` is the private probe record captured from ndonnx 0.17.1.
    Tests and evaluators may additionally inject an installed-signature mapping or
    resolver; no import or network access is needed for synthetic scoring.
    """
    if isinstance(ground_truth, Mapping):
        truth = {str(key): dict(value) for key, value in ground_truth.items()}
    else:
        truth = {str(row["probe_id"]): dict(row) for row in ground_truth}
    rows: list[dict] = []
    if isinstance(responses, Mapping):
        for model, values in responses.items():
            if isinstance(values, Mapping):
                for probe_id, response in values.items():
                    rows.append({"model": model, "probe_id": probe_id, "response": response})
            else:
                for row in values:
                    rows.append({"model": model, **dict(row)})
    else:
        rows = [dict(row) for row in responses]
    per_model: dict[str, list[dict]] = {}
    for row in rows:
        model = str(row["model"])
        probe_id = str(row["probe_id"])
        if probe_id not in truth:
            raise ValueError(f"unknown recall probe {probe_id}")
        expected_row = truth[probe_id]
        qualified = str(expected_row["qualified_name"])
        signature = str(expected_row["signature"])
        if installed_signatures and qualified in installed_signatures:
            signature = str(installed_signatures[qualified])
        if signature_resolver is not None:
            signature = str(signature_resolver(qualified))
        response = row.get("response", row.get("raw_response", ""))
        if not isinstance(response, str):
            raise TypeError("recall responses must be text")
        actual = _declaration(response)
        expected = _expected_declaration(signature)
        kind = str(expected_row.get("kind", "function"))
        exact = _signature_equal(actual, expected, qualified, kind)
        actual_names = set(_parameter_names(actual, drop_receiver=kind == "method")) if actual is not None else set()
        if "parameter_names" in expected_row:
            expected_names = set(str(name) for name in expected_row["parameter_names"])
        else:
            expected_names = set(_parameter_names(expected, drop_receiver=kind == "method")) if expected is not None else set()
        scored = {
            "probe_id": probe_id,
            "exact": exact,
            "parameter_exact": actual is not None and actual_names == expected_names,
            "parameter_f1": _parameter_f1(actual_names, expected_names),
            "refusal": _refusal(response, actual),
        }
        per_model.setdefault(model, []).append(scored)
    result: dict[str, Any] = {}
    for model in sorted(per_model):
        values = per_model[model]
        n = len(values)
        result[model] = {
            "n": n,
            "exact_signatures": sum(row["exact"] for row in values),
            "exact_signature_rate": sum(row["exact"] for row in values) / n if n else None,
            "parameter_set_exact": sum(row["parameter_exact"] for row in values),
            "parameter_set_exact_rate": sum(row["parameter_exact"] for row in values) / n if n else None,
            "parameter_set_f1": statistics.fmean(row["parameter_f1"] for row in values) if n else None,
            "refusals_or_unknown": sum(row["refusal"] for row in values),
            "refusal_or_unknown_rate": sum(row["refusal"] for row in values) / n if n else None,
        }
    fresh_feasibility.assert_count_only(result)
    return result


def _passed(cell: Mapping[str, Any]) -> float:
    if "passed" in cell:
        value = cell["passed"]
        return float(value) if isinstance(value, (bool, int)) and value is not None else math.nan
    outcome = cell.get("outcome")
    if outcome == "pass":
        return 1.0
    if outcome in ("fail", "timeout"):
        return 0.0
    return math.nan


def _mcnemar_exact(fixes: int, breaks: int) -> float:
    discordant = fixes + breaks
    if not discordant:
        return 1.0
    tail = sum(math.comb(discordant, k) for k in range(0, min(fixes, breaks) + 1)) / (2 ** discordant)
    return min(1.0, 2.0 * tail)


def _mean(values: Iterable[float | int | None]) -> float | None:
    kept = [float(value) for value in values if value is not None]
    return statistics.fmean(kept) if kept else None


def _prepare_private(preparation: Any) -> dict:
    if not preparation:
        return {}
    value = _read_json_or_jsonl(preparation)
    return value.get("private", value)


def analyse_results(
    scores: Any,
    *,
    preparation: Any = None,
    families: Mapping[str, str] | None = None,
    api_components: Mapping[str, str] | None = None,
    recall: Mapping[str, Any] | None = None,
    output_dir: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Compute all prespecified paired contrasts and write RESULTS.json/REPORT.md."""
    score_data = _read_json_or_jsonl(scores)
    score_cells = score_data.get("cells", []) if isinstance(score_data, dict) else list(score_data)
    if isinstance(score_data, dict) and "scores" in score_data and not score_cells:
        score_cells = score_data["scores"]
    private = _prepare_private(preparation)
    prepared_cells = private.get("cells", [])
    merged: dict[tuple[str, str, str], dict] = {}
    for row in prepared_cells:
        key = (str(row["model"]), str(row["task_id"]), str(row["arm"]))
        merged[key] = {**dict(row), "passed": None, "outcome": "not_generated"}
    for row in score_cells:
        key = (str(row["model"]), str(row["task_id"]), str(row["arm"]))
        merged[key] = {**merged.get(key, {}), **dict(row)}
    # A0 fallback and byte-identical prompts reuse the canonical answer and its
    # verdict. This join is scoped to task+model+prompt hash, never merely to an
    # arm name or a module hash. Unmatched placebos have no hash and stay missing.
    for key, row in list(merged.items()):
        if not math.isnan(_passed(row)) or row.get("prompt_hash") is None:
            continue
        model, identifier, _arm = key
        sources = [
            (other_key, other) for other_key, other in merged.items()
            if other_key != key and other_key[0] == model and other_key[1] == identifier
            and other.get("prompt_hash") == row.get("prompt_hash") and not math.isnan(_passed(other))
        ]
        if not sources:
            continue
        sources.sort(key=lambda item: (item[1].get("generation") != "physical", item[0][2]))
        source_key, source = sources[0]
        for field in ("passed", "outcome", "assembled_module_sha256", "assembly_mode",
                      "extraction_error", "attempts", "candidate_reused"):
            if field in source:
                row[field] = source[field]
        row["score_reused_from"] = source_key[2]
    rows = list(merged.values())
    family_map = dict(private.get("families", {}))
    family_map.update(dict(families or {}))
    component_map = dict(private.get("task_to_api_component", {}))
    component_map.update(dict(api_components or {}))
    models = list(MODELS) + sorted({str(row["model"]) for row in rows} - set(MODELS))
    result: dict[str, Any] = {
        "analysis": "descriptive; McNemar p-values are exploratory",
        "contrasts": {},
        "arms": {},
    }

    for model in models:
        model_rows = [row for row in rows if str(row["model"]) == model]
        by_cell = {(str(row["task_id"]), str(row["arm"])): row for row in model_rows}
        contrast_output: dict[str, Any] = {}
        for contrast in CONTRASTS:
            left, right = contrast.rsplit("-", 1) if contrast != "O_all-O" else ("O_all", "O")
            # rsplit handles O_all-OP_all incorrectly, so use the frozen arm names.
            left = next(arm for arm in sorted(ARMS, key=len, reverse=True) if contrast.startswith(arm + "-"))
            right = contrast[len(left) + 1:]
            task_ids = sorted({task for task, arm in by_cell if arm in (left, right)})
            a_values, b_values, task_groups, family_groups, component_groups = [], [], [], [], []
            fixes = breaks = ties = 0
            for identifier in task_ids:
                a = _passed(by_cell.get((identifier, left), {}))
                b = _passed(by_cell.get((identifier, right), {}))
                if math.isnan(a) or math.isnan(b):
                    continue
                a_values.append(a)
                b_values.append(b)
                task_groups.append(identifier)
                family_groups.append(str(family_map.get(identifier, by_cell.get((identifier, left), {}).get("family", identifier))))
                component_groups.append(str(component_map.get(identifier, identifier)))
                if a == 1 and b == 0:
                    fixes += 1
                elif a == 0 and b == 1:
                    breaks += 1
                else:
                    ties += 1
            if a_values:
                a_array = np.asarray(a_values, dtype=float)
                b_array = np.asarray(b_values, dtype=float)
                cluster_stats = {
                    "task_level": paired_stats.paired(a_array, b_array, np.asarray(task_groups)),
                    "prompt_family_level": paired_stats.paired(a_array, b_array, np.asarray(family_groups)),
                    "shared_api_component_level": paired_stats.paired(a_array, b_array, np.asarray(component_groups)),
                }
            else:
                empty = {"n": 0, "groups": 0, "a_rate": None, "b_rate": None,
                         "diff_pp": None, "ci_pp": [None, None]}
                cluster_stats = {
                    "task_level": dict(empty),
                    "prompt_family_level": dict(empty),
                    "shared_api_component_level": dict(empty),
                }
            left_rows = [by_cell[(task, left)] for task in sorted({t for t, arm in by_cell if arm == left})]
            right_rows = [by_cell[(task, right)] for task in sorted({t for t, arm in by_cell if arm == right})]
            entry = {
                "label": CONTRAST_LABELS[contrast],
                "n_paired": len(a_values),
                "fixes": fixes,
                "breaks": breaks,
                "ties": ties,
                "mcnemar_exact_two_sided": _mcnemar_exact(fixes, breaks),
                "p_value_interpretation": "descriptive/exploratory",
                "denominators": {
                    left: sum(not math.isnan(_passed(row)) for row in left_rows),
                    right: sum(not math.isnan(_passed(row)) for row in right_rows),
                    "paired": len(a_values),
                    "unmatched_placebo_excluded": sum(
                        row.get("status") == "unmatched_placebo" for row in [*left_rows, *right_rows]
                    ),
                },
                "clustered_bootstrap": cluster_stats,
                **cluster_stats,
            }
            contrast_output[contrast] = entry
        result["contrasts"][model] = contrast_output

        arm_output: dict[str, Any] = {}
        for arm in ARMS:
            values = [row for row in model_rows if str(row["arm"]) == arm]
            scored = [row for row in values if not math.isnan(_passed(row))]
            physical = [row for row in values if row.get("generation") == "physical"]
            reused = [row for row in values if row.get("generation") == "reused"]
            arm_output[arm] = {
                "tasks": len(values),
                "scored": len(scored),
                "passes": int(sum(_passed(row) for row in scored)),
                "pass_rate": statistics.fmean(_passed(row) for row in scored) if scored else None,
                "calls": sum(row.get("prompt_hash") is not None for row in values),
                "physical_calls": len(physical),
                "reused_answers": len(reused),
                "unmatched_placebo": sum(row.get("status") == "unmatched_placebo" for row in values),
                "mean_prompt_tokens": _mean(row.get("prompt_tokens") for row in values),
                "mean_prompt_tokens_physical": _mean(row.get("prompt_tokens") for row in physical),
                "mean_prompt_tokens_reused": _mean(row.get("prompt_tokens") for row in reused),
            }
        result["arms"][model] = arm_output
    if recall is not None:
        result["recall_probe"] = recall
    fresh_feasibility.assert_count_only(result)
    if output_dir is not None:
        destination = Path(output_dir)
        destination.mkdir(parents=True, exist_ok=True)
        (destination / "RESULTS.json").write_text(
            json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8"
        )
        (destination / "REPORT.md").write_text(_report(result), encoding="utf-8")
    return result


def _report(result: Mapping[str, Any]) -> str:
    lines = [
        "# NdonnxEval Documentation Check",
        "",
        "All comparisons are descriptive. Exact two-sided McNemar p-values are exploratory; "
        "bootstrap intervals depend on the stated clustering.",
        "",
    ]
    for model, contrasts in result["contrasts"].items():
        lines.extend([f"## {model}", ""])
        for contrast, row in contrasts.items():
            lines.extend([f"### {contrast}", "", row["label"], ""])
            primary = row["task_level"]
            if not row["n_paired"]:
                lines.extend(["No paired scored answers.", ""])
                continue
            lines.append(
                f"Paired n={row['n_paired']}; rates {primary['a_rate']:.3f} vs {primary['b_rate']:.3f}; "
                f"delta {primary['diff_pp']:+.2f} pp; fixes/breaks/ties "
                f"{row['fixes']}/{row['breaks']}/{row['ties']}; "
                f"McNemar p={row['mcnemar_exact_two_sided']:.6g}."
            )
            for clustering in ("task_level", "prompt_family_level", "shared_api_component_level"):
                stats = row[clustering]
                low, high = stats["ci_pp"]
                lines.append(f"- {clustering}: 95% CI [{low:+.2f}, {high:+.2f}] pp over {stats['groups']} groups.")
            lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    score = sub.add_parser("score", help="assemble and score model answers")
    score.add_argument("--answers", required=True)
    score.add_argument("--tasks", required=True)
    score.add_argument("--hidden-tests")
    score.add_argument("--manifest", required=True)
    score.add_argument("--manifest-sha256", required=True)
    score.add_argument("--image-id")
    score.add_argument("--field-map")
    score.add_argument("--out", required=True, type=Path)
    analyse = sub.add_parser("analyse", help="analyse scored answer cells")
    analyse.add_argument("--scores", required=True)
    analyse.add_argument("--preparation")
    analyse.add_argument("--families")
    analyse.add_argument("--api-components")
    analyse.add_argument("--recall")
    analyse.add_argument("--out-dir", required=True, type=Path)
    args = parser.parse_args(argv)
    if args.command == "score":
        result = score_model_answers(
            args.answers, args.tasks, answer_merge_manifest=args.manifest,
            expected_manifest_sha256=args.manifest_sha256, image_id=args.image_id,
            field_map=args.field_map, hidden_tests=args.hidden_tests,
        )
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(result, indent=1, sort_keys=True, ensure_ascii=False) + "\n", encoding="utf-8")
    else:
        result = analyse_results(
            args.scores, preparation=args.preparation,
            families=_read_json_or_jsonl(args.families) if args.families else None,
            api_components=_read_json_or_jsonl(args.api_components) if args.api_components else None,
            recall=_read_json_or_jsonl(args.recall) if args.recall else None,
            output_dir=args.out_dir,
        )
    return 0


if __name__ == "__main__":  # pragma: no cover - exercised through the CLI
    raise SystemExit(main())
