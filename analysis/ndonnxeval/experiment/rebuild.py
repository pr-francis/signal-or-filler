"""The rebuilt run of the NdonnxEval documentation check: the bound preparation with corrected inputs.

The first run built its prompts with a rule that skips a passage whose body equals the body of a passage
already taken.  A corpus unit without a docstring has an empty body, so every such unit after the first
was skipped as a duplicate, and the arms ``D``, ``O`` and ``O_all`` held one signature-only passage at
most (``EXPERIMENT_NOTE_2026-12-03.md``).  The rebuilt run is described in ``EXPERIMENT_REBUILD_2026-12-03.md``.

Nothing of the bound code is edited.  This module runs the bound ``hosted_bridge.run_hosted_prepare`` and,
for the time of that one call, hands the bound ``prepare.prepare_experiment`` three corrected things:

1. the list that decides what is a duplicate: a passage without a body gets a key of its own, so it is
   no duplicate of another one; a passage with a body keeps its body as its key, as before;
2. the family map itself (``family_of``), where the bound bridge passes the record that holds it;
3. for the same-library placebo, a source line that names the passage's unit like every other block,
   where the bound code writes "unrelated passage".

Every selection rule, limit, seed, wrapper, donor search and count is the bound code's own.
"""
from __future__ import annotations

import argparse
from collections import Counter
import contextlib
import json
from pathlib import Path
import re
from typing import Any, Iterator, Mapping, Sequence

from analysis.ndonnxeval import fresh_feasibility
from analysis.ndonnxeval.experiment import RECALL_PROBE_SIZE, hosted_bridge, prepare
from analysis.gitchameleon import u_core

# A key that no documentation text can equal or contain: it starts with a NUL character.
NO_BODY_KEY = "\x00passage-without-a-body:"
DUPLICATE_RULE = "a passage without a body is no duplicate of another"
_FIRST_BLOCK = re.compile(r"\[Retrieved context 1/(\d+):")
# Counts of the preparation summary that the duplicate rule cannot change: they come from the reference's
# calls and their matching alone, so the rebuilt run must give the first run's values.
UNCHANGED_COUNTS = ("tasks", "eligible", "parseable", "unparseable", "tasks_with_resolved_calls",
                    "resolved_calls", "unresolved_receivers", "matched_calls", "unmatched_calls",
                    "shortened_only")
UNCHANGED_DEPENDENCE_COUNTS = ("tasks", "tasks_total", "unique_resolved_apis", "task_pairs_sharing_api",
                               "api_components_count", "largest_api_component_size")


def duplicate_keys(bodies: Sequence[Any]) -> list[str]:
    """The duplicate key of every passage: its body, or a key of its own when it has no body."""
    if not isinstance(bodies, (list, tuple)):
        raise TypeError("the passage bodies must be a list in passage order")
    return [str(body) if str(body).strip() else f"{NO_BODY_KEY}{number}" for number, body in enumerate(bodies)]


def family_map(record: Any) -> dict[str, str]:
    """The task-to-family map inside the private family record of the feasibility stage."""
    inner = record.get("family_of") if isinstance(record, Mapping) else None
    if not isinstance(inner, Mapping) or not inner:
        raise ValueError("the private family record holds no family_of map")
    return {str(task): str(family) for task, family in inner.items()}


def _named_same_library_placebo(original):
    """The bound same-library placebo, with a source line that names each passage's own unit."""

    def call(identifier, real, matched_unit_indices, passages, bodies, tokenizer, units):
        choice = original(identifier, real, matched_unit_indices, passages, bodies, tokenizer, units)
        for row in choice.get("units", []):
            name = str(units[int(row["unit_index"])]["q"])
            row["name"] = name
            row["source"] = u_core.source_label("ndonnx", prepare.NDONNX_VERSION, name)
        return choice

    return call


def _units_per_task(prompts: Sequence[Mapping[str, Any]], model: str) -> dict[str, dict[str, int]]:
    """For D, O and O_all: how many tasks have 1, 2, 3, ... context blocks in their prompt (one model)."""
    counts: dict[str, Counter] = {arm: Counter() for arm in ("D", "O", "O_all")}
    for record in prompts:
        if record.get("kind") != "task" or record.get("model") != model:
            continue
        found = _FIRST_BLOCK.search(str(record["messages"][1]["content"]))
        blocks = found.group(1) if found else "0"
        for arm in record.get("arms", []):
            if arm in counts:
                counts[arm][blocks] += 1
    return {arm: dict(sorted(value.items(), key=lambda item: int(item[0]))) for arm, value in counts.items()}


def check_summary(public: Mapping[str, Any], first_summary: Mapping[str, Any] | None) -> None:
    """Stop a preparation whose summary does not show what the dated text asks, before anything is written."""
    units = public["rebuilt"]["units_per_task"]
    if any(int(blocks) > 3 for blocks in units.get("O", {})):
        raise ValueError("an O prompt holds more than three units")
    tasks = sum(units.get("O_all", {}).values())
    more_than_one = sum(count for blocks, count in units.get("O_all", {}).items() if int(blocks) > 1)
    if tasks and 2 * more_than_one <= tasks:
        raise ValueError("O_all holds more than one unit for no more than half of the tasks")
    if sum(public["fallback_to_A0"].values()):
        raise ValueError("an arm fell back to A0")
    if first_summary is None:
        return
    differing = [key for key in UNCHANGED_COUNTS if public.get(key) != first_summary.get(key)]
    differing += ["shared_api_dependence." + key for key in UNCHANGED_DEPENDENCE_COUNTS
                  if public["shared_api_dependence"].get(key) != first_summary["shared_api_dependence"].get(key)]
    if differing:
        raise ValueError("counts that the duplicate rule cannot change differ from the first run: "
                         + ", ".join(differing))


@contextlib.contextmanager
def rebuilt_preparation(expected_families: int | None = None,
                        first_summary: Mapping[str, Any] | None = None,
                        check: bool = False) -> Iterator[None]:
    """Hand the bound preparation its corrected inputs for the time of one call, then put it back."""
    original_prepare = prepare.prepare_experiment
    original_same = prepare._same_library_placebo

    def prepare_rebuilt(tasks, units, passages, bodies, scores_by_task, tokenizer, **kwargs):
        families = family_map(kwargs.get("families"))
        eligible = [prepare.task_id(task) for task in tasks if task.get("eligible", True)]
        missing = sum(identifier not in families for identifier in eligible)
        if missing:
            raise ValueError(f"the family map lacks {missing} eligible tasks")
        found = len({families[identifier] for identifier in eligible})
        if expected_families is not None and found != expected_families:
            raise ValueError(f"the family map gives {found} families, the committed record {expected_families}")
        kwargs["families"] = families
        result = original_prepare(tasks, units, passages, duplicate_keys(bodies), scores_by_task, tokenizer, **kwargs)
        written = json.dumps([result["public"], result["private"],
                              [record["messages"] for record in result["prompts"]]], ensure_ascii=False)
        if NO_BODY_KEY[1:] in written:
            raise ValueError("a duplicate key reached a prompt or a record")
        models = sorted({str(record["model"]) for record in result["prompts"]})
        result["public"]["rebuilt"] = {
            "duplicate_rule": DUPLICATE_RULE,
            "passages": len(bodies),
            "passages_without_body": sum(not str(body).strip() for body in bodies),
            "prompt_families": found,
            "units_per_task": _units_per_task(result["prompts"], models[0]) if models else {},
        }
        fresh_feasibility.assert_count_only(result["public"])
        if check:
            check_summary(result["public"], first_summary)
        return result

    prepare.prepare_experiment = prepare_rebuilt
    prepare._same_library_placebo = _named_same_library_placebo(original_same)
    try:
        yield
    finally:
        prepare.prepare_experiment = original_prepare
        prepare._same_library_placebo = original_same


def run_hosted_prepare_rebuilt(work, results_dir, u_inputs, u_retrieval, tokenizer, out_public, out_private,
                               out_prompts, *, expected_u_rows: int = 184,
                               recall_probe_size: int = RECALL_PROBE_SIZE) -> dict[str, Any]:
    """The bound hosted preparation, run once with the corrected inputs."""
    committed = json.loads((Path(results_dir) / "families.json").read_text(encoding="utf-8"))
    expected = int(committed["ndonnxeval"]["families"])
    first = json.loads((Path(results_dir).parent / "fresh_tasks_exp" / "prep_summary.json").read_text(encoding="utf-8"))
    with rebuilt_preparation(expected_families=expected, first_summary=first, check=True):
        return hosted_bridge.run_hosted_prepare(
            work, results_dir, u_inputs, u_retrieval, tokenizer, out_public, out_private, out_prompts,
            expected_u_rows=expected_u_rows, recall_probe_size=recall_probe_size,
        )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("hosted-prepare", help="the bound evaluator-side preparation with the corrected inputs")
    prep.add_argument("--work", required=True, type=Path)
    prep.add_argument("--results-dir", required=True, type=Path)
    prep.add_argument("--u-inputs", required=True, type=Path)
    prep.add_argument("--u-retrieval", required=True, type=Path)
    prep.add_argument("--tokenizer-path", required=True)
    prep.add_argument("--out-public", required=True, type=Path)
    prep.add_argument("--out-private", required=True, type=Path)
    prep.add_argument("--out-prompts", required=True, type=Path)
    prep.add_argument("--expected-u-rows", type=int, default=184)
    prep.add_argument("--recall-probe-size", type=int, default=RECALL_PROBE_SIZE)
    args = parser.parse_args(argv)
    summary = run_hosted_prepare_rebuilt(
        args.work, args.results_dir, args.u_inputs, args.u_retrieval,
        hosted_bridge._load_tokenizer(args.tokenizer_path), args.out_public, args.out_private,
        args.out_prompts, expected_u_rows=args.expected_u_rows, recall_probe_size=args.recall_probe_size,
    )
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
