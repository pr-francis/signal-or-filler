"""Compute aggregate NdonnxEval contrasts on the evaluator's machine.

Compare task and prompt-family intervals, score missing verdicts as failures
in a sensitivity run, and count shared prompts across runs. A rebuilt placebo
without a donor has no answer and drops out of its paired comparisons.
Only counts and summary statistics leave the private workspace.
"""
from __future__ import annotations

import argparse
import ast
import gzip
import hashlib
import json
import math
import re
import sys
import tarfile
from pathlib import Path

DEMO = Path(__file__).resolve().parents[3]
if str(DEMO) not in sys.path:               # the script runs in isolated mode, so it names its own code folder
    sys.path.insert(0, str(DEMO))

import numpy as np  # noqa: E402

from adaptcode.evaluation import stats as paired_stats  # noqa: E402
from analysis.ndonnxeval import fresh_feasibility  # noqa: E402
from analysis.ndonnxeval.experiment import ARMS, MODELS, hosted_bridge, prepare, score_and_analyse  # noqa: E402

# The amendment whose section 6.6 this step carries out (analysis/ndonnxeval/EXPERIMENT_AMENDMENT_2026-12-03.md).
AMENDMENT_SHA256 = "f03aca581567a104f3bc9e2cd5a35df6e4f08f16aa025ffd3b573808c951d453"
# The dated text of the rebuilt run, whose section 4 the step follows when it reads that run
# (analysis/ndonnxeval/EXPERIMENT_REBUILD_2026-12-03.md).
REBUILD_SHA256 = "d1aedf8205b8d8d511a8508703bc782e59bf0bbcea1ff5249c8dfa2f0c8b2988"
ANSWER_TOKEN_LIMIT = 512                    # the frozen decoding: at most 512 new tokens (colab_generate.py)

FROZEN_EIGHT = tuple(score_and_analyse.CONTRASTS)
PLACEBO_AGAINST_NO_CONTEXT = ("OP_all-A0", "OP-A0", "P-A0", "OP_same-A0")      # the order of section 6.6, item 1
TWELVE = FROZEN_EIGHT + PLACEBO_AGAINST_NO_CONTEXT
# "X-Y" is X minus Y.
ARMS_OF = {"D-P": ("D", "P"), "D-A0": ("D", "A0"), "O-OP": ("O", "OP"), "O-A0": ("O", "A0"),
           "O_all-OP_all": ("O_all", "OP_all"), "O_all-OP_same": ("O_all", "OP_same"), "O_all-A0": ("O_all", "A0"),
           "O_all-O": ("O_all", "O"), "OP_all-A0": ("OP_all", "A0"), "OP-A0": ("OP", "A0"), "P-A0": ("P", "A0"),
           "OP_same-A0": ("OP_same", "A0")}
OUTCOMES = {"pass": True, "fail": False, "timeout": False, "infrastructure": None}     # outcome and its `passed`
VERDICTS = ("pass", "fail", "timeout")
NO_PLACEBO = "unmatched_placebo"            # the bound code's status and outcome of a placebo without an exact donor
PLACEBO_ARMS = ("P", "OP", "OP_all", "OP_same")
MISSING_NAME = re.compile(r"(?<![A-Za-z0-9_])(?:NameError|ImportError|ModuleNotFoundError)(?![A-Za-z0-9_])")

# the words of the output
WHAT = "count-only step of section 6.6 of EXPERIMENT_AMENDMENT_2026-12-03.md: counts, flags and checksums only"
WHAT_REBUILT = ("count-only step of section 6.6 of EXPERIMENT_AMENDMENT_2026-12-03.md for the rebuilt run, with the "
                "additions of section 4 of EXPERIMENT_REBUILD_2026-12-03.md: counts, flags and checksums only")
COMPUTED, IN_PART, NOT_COMPUTED = "computed", "computed in part", "not computed"
ITEM_1, ITEM_2, ITEM_3, ITEM_4, ITEM_5 = (
    "item_1_placebo_against_no_context", "item_2_prompt_families_as_groups", "item_3_no_verdict_counted_as_failure",
    "item_4_counts", "item_5_recall_probe")
AT_THE_LIMIT = "answers_that_ended_at_the_512_token_limit"
NAMES_AN_ERROR = "complete_module_cells_whose_kept_test_output_names_a_name_or_import_error"
SHARE_ONE_PROMPT = "tasks_where_both_arms_share_one_prompt"
LINE_KEYS = ("n_paired", "fixes", "breaks", "diff_pp", "ci_pp", "groups", "mcnemar_exact_two_sided")
PROBE_COUNT_KEYS = ("n", "exact_signatures", "parameter_set_exact", "refusals_or_unknown")     # the scorer's counts
PROBE_KEYS = ("stored_signatures", "stored_signatures_that_can_be_parsed", "parseable_signatures_without_a_parameter",
              "both_readings_agree_on_every_stored_signature", "counts_over_the_parseable_items")
# The additions of the rebuild text's section 4, given for the rebuilt run only.
ADDITIONS = "additions_of_section_4_of_the_rebuild_text"
NO_PLACEBO_COUNT = "tasks_without_a_placebo_of_the_exact_length"
REPEAT = "repeat_on_the_prompts_that_both_runs_share"
TASK_PROMPTS, TASK_SAME_ANSWER, TASK_BOTH_VERDICTS, TASK_VERDICTS_AGREE, PROBE_PROMPTS, PROBE_SAME_ANSWER, SAME_PROMPT = (
    "task_prompts_in_both_runs", "task_prompts_with_the_same_answer_byte_for_byte",
    "task_prompts_with_a_verdict_in_both_runs", "task_prompts_whose_verdicts_agree",
    "probe_prompts_in_both_runs", "probe_prompts_with_the_same_answer_byte_for_byte",
    "tasks_with_the_same_prompt_in_both_runs")
REPEAT_KEYS = (TASK_PROMPTS, TASK_SAME_ANSWER, TASK_BOTH_VERDICTS, TASK_VERDICTS_AGREE, PROBE_PROMPTS,
               PROBE_SAME_ANSWER, SAME_PROMPT)

# Checks without which no number is given.
CHECKS_OF_THE_FILES = (           # evaluated first; a private file is read only when its own check holds
    "the_amendment_has_its_pinned_checksum",
    "the_scored_cells_are_the_ones_the_scoring_summary_names",
    "the_results_file_is_the_one_the_scoring_summary_names",
    "the_private_preparation_is_the_one_the_prompt_manifest_names",
)
CHECKS_OF_THE_SHAPE = (
    "the_cells_were_scored_from_the_answers_the_merge_records_name",
    "every_arm_of_both_models_has_one_cell_for_each_task",
    "every_cell_has_a_prompt_and_a_known_outcome",
    "every_cell_has_its_scored_candidate",
)
CHECKS_OF_THE_RUN = (
    "every_arm_of_both_models_has_the_verdicts_of_a_complete_run",
    "the_frozen_eight_recomputed_from_the_cells_equal_the_results_file",
)
CHECKS_OF_THE_CELLS = CHECKS_OF_THE_FILES + CHECKS_OF_THE_SHAPE + CHECKS_OF_THE_RUN
# Checks of one item each: when one fails, that item reads "not computed".
CHECKS_OF_THE_FAMILIES = (
    "the_family_ids_are_the_ones_the_families_record_names",
    "the_state_archive_has_its_pinned_checksum",
    "the_family_map_holds_every_task",
)
CHECKS_OF_THE_ANSWERS = (
    "the_answers_are_the_ones_the_merge_records_name",
    "every_prompt_has_one_answer_with_a_known_finish_reason",
)
CHECKS_OF_THE_PROBE = (
    "the_answers_are_the_ones_the_merge_records_name",
    "every_probe_item_has_one_answer",
    "the_stored_parameter_names_are_the_preparations_reading",
    "the_probe_recomputed_over_all_items_equals_the_results_file",
)
CHECKS = tuple(dict.fromkeys(CHECKS_OF_THE_CELLS + CHECKS_OF_THE_FAMILIES + CHECKS_OF_THE_ANSWERS + CHECKS_OF_THE_PROBE))
# The further checks of the rebuilt run. Without the first two, no number is given; the others are the repeat's.
CHECKS_OF_THE_REBUILT_FILES = ("the_rebuild_text_has_its_pinned_checksum",)
CHECKS_OF_THE_PAIR = (            # which run is which: evaluated from checksums, before a private file is parsed
    "the_first_runs_committed_output_has_its_pinned_checksum",
    "the_first_runs_inputs_are_the_ones_its_committed_output_names",
    "the_rebuilt_runs_files_are_not_the_first_runs",
)
CHECKS_OF_THE_REBUILT_SHAPE = ("the_placebos_without_a_donor_are_the_ones_the_preparation_names",)
CHECKS_OF_THE_FIRST_RUN = (
    "every_check_of_the_first_run_holds_here",
    "the_first_runs_step_recomputed_here_equals_its_committed_output",
    "every_prompt_has_one_outcome_in_each_run",
)
CHECKS_OF_THE_REPEAT = CHECKS_OF_THE_ANSWERS + ("every_probe_item_has_one_answer",) + CHECKS_OF_THE_FIRST_RUN
CHECKS_OF_THE_REBUILT_RUN = (CHECKS_OF_THE_REBUILT_FILES + CHECKS_OF_THE_PAIR + CHECKS_OF_THE_REBUILT_SHAPE
                             + CHECKS_OF_THE_FIRST_RUN)
COMPARED_WITH_THE_COMMITTED_OUTPUT = ("status", "every_check_holds", "checks", "models")
IDENTITY_KEYS = ("amendment_sha256", "script_sha256", "commit", "score_release", "inputs", "scored_cells_sha256",
                 "private_prep_sha256", "family_ids_sha256", "state_archive_sha256", "results_sha256",
                 "scoring_summary_sha256", *(f"generations_sha256_{model}" for model in MODELS),
                 "rebuild_text_sha256", "first_run", "count_step_output_sha256")
WORDS = frozenset({
    WHAT, COMPUTED, IN_PART, NOT_COMPUTED, "what", "status", "identity", "checks", "every_check_holds", "models",
    "failed_checks", ITEM_1, ITEM_2, ITEM_3, ITEM_4, ITEM_5, AT_THE_LIMIT, NAMES_AN_ERROR, SHARE_ONE_PROMPT,
    *MODELS, *ARMS, *TWELVE, *LINE_KEYS, *PROBE_COUNT_KEYS, *PROBE_KEYS, *CHECKS, *IDENTITY_KEYS,
    WHAT_REBUILT, ADDITIONS, NO_PLACEBO_COUNT, REPEAT, *REPEAT_KEYS, *CHECKS_OF_THE_REBUILT_RUN})
# What may stand in the identity block: a checksum, a commit, and the tag of the run that the block names. The
# first run's tag has the shape of the first scoring workflow's releases, the rebuilt run's that of its own.
IDENTITY_VALUE = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}|fresh-exp-score-[0-9]+")
IDENTITY_VALUE_OF_THE_REBUILT_RUN = re.compile(r"[0-9a-f]{40}|[0-9a-f]{64}|fresh-exp-rebuilt-score-[0-9]+")


def refuse(message: str):
    raise SystemExit("refused: " + message)


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# items 1 to 3
def verdict(cell) -> float:
    """1.0 for a pass, 0.0 for a fail or a timeout, NaN for no verdict: the bound analysis's own reading."""
    return score_and_analyse._passed(cell or {})


def contrast_line(cells: dict, contrast: str, *, groups: dict | None = None, missing_as_failure: bool = False,
                  p_value: bool = True) -> dict:
    """One contrast "X minus Y" of one model. `cells` maps (task, arm) to a scored cell. Pairs are the tasks with
    a verdict in both arms, in the order of the task ids, as the bound analysis takes them; `groups` maps a task
    to its family (tasks are the groups without it)."""
    left, right = ARMS_OF[contrast]
    a_values, b_values, labels = [], [], []
    fixes = breaks = 0
    for task in sorted({task for task, arm in cells if arm in (left, right)}):
        a, b = verdict(cells.get((task, left))), verdict(cells.get((task, right)))
        if missing_as_failure:              # a cell that exists and has no verdict counts as a failed answer
            a = 0.0 if (task, left) in cells and math.isnan(a) else a
            b = 0.0 if (task, right) in cells and math.isnan(b) else b
        if math.isnan(a) or math.isnan(b):
            continue
        a_values.append(a)
        b_values.append(b)
        labels.append(str(task if groups is None else groups[task]))
        fixes += a == 1 and b == 0
        breaks += a == 0 and b == 1
    line = {"n_paired": len(a_values), "fixes": fixes, "breaks": breaks, "diff_pp": None, "ci_pp": [None, None]}
    group_count = 0
    if a_values:
        stats = paired_stats.paired(np.asarray(a_values, dtype=float), np.asarray(b_values, dtype=float),
                                    np.asarray(labels))
        line["diff_pp"], line["ci_pp"], group_count = stats["diff_pp"], list(stats["ci_pp"]), stats["groups"]
    if groups is not None:
        line["groups"] = group_count
    if p_value:
        line["mcnemar_exact_two_sided"] = score_and_analyse._mcnemar_exact(fixes, breaks) if a_values else None
    return line


def placebo_against_no_context(cells: dict) -> dict:
    """Item 1: each placebo arm minus no context, tasks as groups, with the exact McNemar p-value."""
    return {contrast: contrast_line(cells, contrast) for contrast in PLACEBO_AGAINST_NO_CONTEXT}


def families_as_groups(cells: dict, family_of: dict) -> dict:
    """Item 2: the twelve contrasts with whole prompt families resampled. A sensitivity reading: no p-value."""
    return {contrast: contrast_line(cells, contrast, groups=family_of, p_value=False) for contrast in TWELVE}


def no_verdict_as_failure(cells: dict) -> dict:
    """Item 3: the twelve contrasts with every cell without a verdict counted as a failure, tasks as groups."""
    return {contrast: contrast_line(cells, contrast, missing_as_failure=True) for contrast in TWELVE}


# item 4
def answers_at_the_limit(cells: dict, finish_reason: dict) -> dict:
    """For each arm, the cells whose answer ended at the token limit. `finish_reason` maps a prompt hash to the
    finish reason of its answer; two arms that share a prompt share the answer, and it counts in both."""
    return {arm: sum(1 for (_task, cell_arm), cell in cells.items()
                     if cell_arm == arm and finish_reason[cell["prompt_hash"]] == "length") for arm in ARMS}


def names_an_error(candidate: dict) -> bool:
    """Whether any kept test output of a scored candidate holds one of the three exception names as a whole word."""
    return any(isinstance(attempt, dict) and isinstance(attempt.get("output_tail"), str)
               and MISSING_NAME.search(attempt["output_tail"]) is not None for attempt in candidate.get("attempts", []))


def complete_modules_naming_an_error(cells: dict, candidates: dict) -> dict:
    """For each arm, the complete-module cells whose kept test output names a NameError, an ImportError or a
    ModuleNotFoundError, in any attempt and whatever the verdict. `candidates` maps (task, module checksum) to the
    scored candidate with its attempts. A module can be reached by a complete-module answer and by a body
    completion; the candidate then carries the mode of whichever cell came first, so the cell's own mode decides."""
    return {arm: sum(1 for (task, cell_arm), cell in cells.items()
                     if cell_arm == arm and cell["assembly_mode"] == "complete_module"
                     and names_an_error(candidates[(task, cell["assembled_module_sha256"])])) for arm in ARMS}


def tasks_sharing_one_prompt(cells: dict) -> dict:
    """For each of the twelve contrasts, the tasks where its two arms have one and the same prompt."""
    counts = {}
    for contrast in TWELVE:
        left, right = ARMS_OF[contrast]
        counts[contrast] = sum(
            1 for task in {task for task, arm in cells if arm == left}
            if (task, right) in cells and cells[(task, left)]["prompt_hash"] is not None
            and cells[(task, left)]["prompt_hash"] == cells[(task, right)]["prompt_hash"])
    return counts


# item 5
def preparation_reads(signature: str) -> bool:
    """Whether the preparation could read a stored signature. `prepare._signature_parameters` stores an empty
    list both for a signature without parameters and for one it cannot read; this repeats its reading to tell
    the two apart."""
    text = " ".join(signature.split()).strip()
    try:
        if text.startswith("("):
            prepare.ast_parse_arguments(text)
        else:
            tree = ast.parse(text if text.startswith(("def ", "async def ")) else "def _f" + text)
            next(node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)))
        return True
    except (SyntaxError, ValueError, StopIteration):
        return False


def scorer_reads(signature: str) -> bool:
    return score_and_analyse._expected_declaration(signature) is not None


def recall_probe(truth: list, answers: dict, model: str) -> dict:
    """Item 5 for one model. `truth` is the stored probe record; `answers` maps a probe id to the model's answer.
    The counts over the parseable items are the bound scorer's four counts, from a run on those items only."""
    readable = [row for row in truth if preparation_reads(str(row["signature"])) and scorer_reads(str(row["signature"]))]
    rows = [{"model": model, "probe_id": row["probe_id"], "response": answers[row["probe_id"]]} for row in readable]
    scored = score_and_analyse.score_recall_probe(rows, truth)[model] if rows else dict.fromkeys(PROBE_COUNT_KEYS, 0)
    return {
        "stored_signatures": len(truth),
        "stored_signatures_that_can_be_parsed": len(readable),
        "parseable_signatures_without_a_parameter": sum(1 for row in readable if not row["parameter_names"]),
        "both_readings_agree_on_every_stored_signature": all(
            preparation_reads(str(row["signature"])) == scorer_reads(str(row["signature"])) for row in truth),
        "counts_over_the_parseable_items": {key: scored[key] for key in PROBE_COUNT_KEYS},
    }


# the additions of the rebuild text's section 4
def is_without_a_placebo(cell: dict) -> bool:
    """The cell that the bound code writes for a placebo without an exact donor, and nothing else: a placebo arm,
    no prompt, no answer, no candidate, no verdict."""
    return (cell.get("status") == NO_PLACEBO and cell.get("outcome") == NO_PLACEBO
            and cell.get("arm") in PLACEBO_ARMS and cell.get("prompt_hash") is None and cell.get("passed") is None
            and cell.get("assembled_module_sha256") is None and cell.get("assembly_mode") is None)


def tasks_without_a_placebo(scored_cells: list, model: str) -> dict:
    """For each placebo arm of one model, the tasks that have no placebo of the exact length."""
    return {arm: sum(1 for cell in scored_cells if str(cell["model"]) == model and str(cell["arm"]) == arm
                     and cell["outcome"] == NO_PLACEBO) for arm in PLACEBO_ARMS}


def outcomes_of_each_prompt(cells: dict) -> dict:
    """The outcomes of the cells of each task prompt of one model. A task prompt is a prompt of one task: the
    task and the prompt hash, as the bound preparation keys it. Arms that share a prompt share its answer and
    its scored candidate, so a sound run has one outcome for each prompt."""
    outcomes: dict = {}
    for (task, _arm), cell in cells.items():
        outcomes.setdefault((task, cell["prompt_hash"]), set()).add(cell["outcome"])
    return outcomes


def one_outcome_for_each_prompt(cells: dict) -> bool:
    return all(len(found) == 1 for found in outcomes_of_each_prompt(cells).values())


def one_outcome_for_each_prompt_in_each_run(*runs: dict) -> bool:
    """Every run, given by its `cells` by model, has one outcome for each task prompt of each model."""
    return all(one_outcome_for_each_prompt(run["cells"][model]) for run in runs for model in MODELS)


def repeat_on_shared_prompts(first: dict, rebuilt: dict) -> dict:
    """Rule 7 for one model. Each run is given by `cells` ((task, arm) to a scored cell with an answer), `probes`
    (the prompt hashes of its probe items) and `texts` (a prompt hash to the text of its answer). A task prompt
    is a prompt of one task (the task and the prompt hash); it is counted once, however many arms use it. Two
    verdicts agree when both are a pass or neither is (a timeout is a failed answer, as in the contrasts); a
    prompt without a verdict in one of the runs is not among them."""
    outcome = [{prompt: next(iter(found)) for prompt, found in outcomes_of_each_prompt(run["cells"]).items()}
               for run in (first, rebuilt)]
    tasks = sorted(set(outcome[0]) & set(outcome[1]))
    probes = sorted(set(first["probes"]) & set(rebuilt["probes"]))
    judged = [prompt for prompt in tasks if outcome[0][prompt] in VERDICTS and outcome[1][prompt] in VERDICTS]

    def same_answer(prompt) -> bool:
        return isinstance(first["texts"][prompt], str) and first["texts"][prompt] == rebuilt["texts"][prompt]

    return {
        TASK_PROMPTS: len(tasks),
        TASK_SAME_ANSWER: sum(1 for _task, prompt in tasks if same_answer(prompt)),
        TASK_BOTH_VERDICTS: len(judged),
        TASK_VERDICTS_AGREE: sum(1 for prompt in judged
                                 if (outcome[0][prompt] == "pass") == (outcome[1][prompt] == "pass")),
        PROBE_PROMPTS: len(probes),
        PROBE_SAME_ANSWER: sum(1 for prompt in probes if same_answer(prompt)),
        SAME_PROMPT: {arm: sum(1 for (task, cell_arm), cell in rebuilt["cells"].items()
                               if cell_arm == arm and (task, arm) in first["cells"]
                               and first["cells"][(task, arm)]["prompt_hash"] == cell["prompt_hash"]) for arm in ARMS},
    }


def same_values(mine, theirs) -> bool:
    """Two outputs of the step, value by value: the same keys, words and flags, and numbers that are close."""
    if isinstance(mine, dict):
        return (isinstance(theirs, dict) and set(mine) == set(theirs)
                and all(same_values(mine[key], theirs[key]) for key in mine))
    if isinstance(mine, (list, tuple)):
        return (isinstance(theirs, (list, tuple)) and len(mine) == len(theirs)
                and all(same_values(a, b) for a, b in zip(mine, theirs)))
    if mine is None or theirs is None or isinstance(mine, (bool, str)) or isinstance(theirs, (bool, str)):
        return type(mine) is type(theirs) and mine == theirs
    return isinstance(mine, (int, float)) and isinstance(theirs, (int, float)) and close(mine, theirs)


# the guards
def fixed_words_only(value, *, depth: int = 0, identity: bool = False, allowed=IDENTITY_VALUE) -> None:
    """The output holds numbers, flags and words that this file fixes; a checksum, a commit or the release's tag
    may stand in the identity block only. Nothing that was read can be written as text. The tag must be the tag
    of the run that the block names: the rebuilt run's in the output for the rebuilt run, and the first run's
    under `first_run` there and in the output for the first run."""
    if depth == 0 and isinstance(value, dict) and value.get("what") == WHAT_REBUILT:
        allowed = IDENTITY_VALUE_OF_THE_REBUILT_RUN
    if isinstance(value, dict):
        for key, item in value.items():
            if key not in WORDS:
                refuse("the output holds a key that is not one of the step's fixed words")
            fixed_words_only(item, depth=depth + 1, identity=identity or (depth == 0 and key == "identity"),
                             allowed=IDENTITY_VALUE if identity and key == "first_run" else allowed)
    elif isinstance(value, (list, tuple)):
        for item in value:
            fixed_words_only(item, depth=depth + 1, identity=identity, allowed=allowed)
    elif isinstance(value, str):
        if value not in WORDS and not (identity and allowed.fullmatch(value)):
            refuse("the output holds a string that is not one of the step's fixed words")
    elif isinstance(value, float):
        if not math.isfinite(value):
            refuse("the output holds a number that is not finite")
    elif value is not None and not isinstance(value, (bool, int)):
        refuse("the output holds a value that is not a number, a flag or a fixed word")


def guarded_text(document: dict, private_texts) -> str:
    """The output as text, after the step's own guard and the two public guards of the experiment."""
    fixed_words_only(document)
    return fresh_feasibility.checked_json(document, private_texts)


def strings_of(value):
    """Every string of a private record, keys included: what the output must never repeat a piece of."""
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from strings_of(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from strings_of(item)


# the checks
def one_cell_for_each_task(scored_cells: list, prepared_cells: list, expected_tasks: int) -> bool:
    """Every arm of both models has exactly one scored cell for each of the expected number of tasks, and the
    scored cells are the prepared cells: the same model, task, arm and prompt hash."""
    scored = [(str(c.get("model")), str(c.get("task_id")), str(c.get("arm"))) for c in scored_cells]
    prepared = {(str(c.get("model")), str(c.get("task_id")), str(c.get("arm"))): c.get("prompt_hash")
                for c in prepared_cells}
    tasks = {task for _model, task, _arm in scored}
    wanted = {(model, task, arm) for model in MODELS for task in tasks for arm in ARMS}
    return (len(tasks) == expected_tasks and len(scored) == len(set(scored)) and set(scored) == wanted
            and len(prepared_cells) == len(prepared) and set(prepared) == wanted
            and all(prepared[(str(c["model"]), str(c["task_id"]), str(c["arm"]))] == c.get("prompt_hash")
                    for c in scored_cells))


def has_a_prompt_and_a_known_outcome(cell: dict) -> bool:
    outcome = cell.get("outcome")
    return (isinstance(cell.get("prompt_hash"), str) and bool(cell["prompt_hash"])
            and outcome in OUTCOMES and cell.get("passed") is OUTCOMES[outcome])


def is_a_sound_cell(cell: dict, rebuilt: bool) -> bool:
    """A cell with a prompt and a known outcome; in the rebuilt run also the cell of a placebo without a donor,
    which must then be that cell in every field."""
    if rebuilt and NO_PLACEBO in (cell.get("status"), cell.get("outcome")):
        return is_without_a_placebo(cell)
    return has_a_prompt_and_a_known_outcome(cell)


def placebos_without_a_donor_are_the_prepared_ones(scored_cells: list, prepared_cells: list, public_counts) -> bool:
    """The scored cells without a placebo are the cells that the preparation wrote without one, and for each arm
    their number over both models is the one in the committed preparation summary."""
    def key(cell):
        return str(cell.get("model")), str(cell.get("task_id")), str(cell.get("arm"))
    scored = {key(cell) for cell in scored_cells if cell.get("outcome") == NO_PLACEBO}
    prepared = {key(cell) for cell in prepared_cells if cell.get("status") == NO_PLACEBO}
    return (scored == prepared and isinstance(public_counts, dict)
            and all(public_counts.get(arm) == sum(1 for _model, _task, cell_arm in scored if cell_arm == arm)
                    for arm in ARMS))


def has_its_candidate(cell: dict, candidates: dict) -> bool:
    """The cell's assembled module is among the scored candidates of its task, with the cell's outcome. The
    candidate's own mode is not compared: candidates are shared across arms and models (see item 4)."""
    candidate = candidates.get((str(cell.get("task_id")), cell.get("assembled_module_sha256")))
    return (candidate is not None and candidate.get("outcome") == cell.get("outcome")
            and cell.get("assembly_mode") in ("complete_module", "body_completion")
            and isinstance(candidate.get("attempts"), list))


def answers_digest(image_id, scored_cells: list, merge_records: dict) -> str:
    """The digest that `hosted_bridge.run_hosted_score` computes from the committed merge records before it
    scores, and that the scorer verifies and writes into the scored cells."""
    payload = {"image_id": image_id, "models": {
        model: {"answers": sum(1 for cell in scored_cells if str(cell.get("model")) == model),
                "generations_sha256": merge_records[model].get("generations_sha256")} for model in MODELS}}
    return prepare.sha256_text(prepare.canonical_json(payload))


def has_the_verdicts_of_a_complete_run(scored_cells: list, least: int) -> bool:
    """Every arm of both models has a verdict (pass, fail or timeout) for at least `least` tasks (section 6.5).
    In the rebuilt run an arm can have tasks without a placebo; such a cell has no answer, and the arm then needs
    `least` minus their number: a verdict for all but as many of its cells with an answer as `least` leaves of
    all tasks (rebuild text, section 4: all but at most 8, as 156 of 164 leaves 8)."""
    def count(model, arm, outcomes):
        return sum(1 for cell in scored_cells if str(cell["model"]) == model and str(cell["arm"]) == arm
                   and cell["outcome"] in outcomes)
    return all(count(model, arm, VERDICTS) >= least - count(model, arm, (NO_PLACEBO,))
               for model in MODELS for arm in ARMS)


def close(mine, published) -> bool:
    if mine is None or published is None:
        return mine is None and published is None
    return math.isclose(mine, published, rel_tol=1e-12, abs_tol=1e-9)


def same_as_published(line: dict, published) -> bool:
    """A recomputed frozen contrast against its entry in the published results file."""
    if not isinstance(published, dict) or not isinstance(published.get("task_level"), dict):
        return False
    level = published["task_level"]
    if (line["n_paired"], line["fixes"], line["breaks"]) != (
            published.get("n_paired"), published.get("fixes"), published.get("breaks")):
        return False
    if not line["n_paired"]:
        return level.get("n") == 0
    interval = level.get("ci_pp")
    return (level.get("n") == line["n_paired"] and level.get("groups") == line["n_paired"]
            and close(line["diff_pp"], level.get("diff_pp"))
            and isinstance(interval, (list, tuple)) and len(interval) == 2
            and close(line["ci_pp"][0], interval[0]) and close(line["ci_pp"][1], interval[1])
            and close(line["mcnemar_exact_two_sided"], published.get("mcnemar_exact_two_sided")))


def answers_are_usable(rows: list, cells: dict) -> bool:
    """One answer row for each prompt hash, every cell's prompt among them, a finish reason of `stop` or
    `length` in every row, and the full number of new tokens in every row that ended at the limit."""
    hashes = [row.get("prompt_hash") for row in rows]
    return (len(hashes) == len(set(hashes))
            and all(cell["prompt_hash"] in set(hashes) for cell in cells.values())
            and all(row.get("finish_reason") in ("stop", "length") for row in rows)
            and all(row.get("gen_tokens") == ANSWER_TOKEN_LIMIT for row in rows if row.get("finish_reason") == "length"))


def probe_answers(prompt_map: list, rows: list, model: str) -> dict | None:
    """The model's answer to each probe item, joined by prompt hash as the bridge joins them; none when an item
    has no answer or more than one prompt."""
    of_model = [row for row in prompt_map if str(row["model"]) == model]
    probes = {row["prompt_hash"]: str(row["probe_id"]) for row in of_model}
    by_hash = {row.get("prompt_hash"): row for row in rows}
    if (len(probes) != len(of_model) or len(set(probes.values())) != len(probes)
            or any(prompt_hash not in by_hash for prompt_hash in probes)):
        return None
    return {probe_id: hosted_bridge._response_text(by_hash[prompt_hash]) for prompt_hash, probe_id in probes.items()}


def same_numbers(mine: dict, published) -> bool:
    return (isinstance(published, dict) and set(mine) == set(published)
            and all(close(mine[key], published[key]) for key in mine))


# the step
def item(checks: dict, names, make):
    """What `make` gives when every named check holds; otherwise "not computed" with the checks that failed."""
    if all(checks[name] is True for name in names):
        return make()
    return {"status": NOT_COMPUTED, "failed_checks": [name for name in names if checks[name] is False]}


def inputs_of(source: dict) -> dict:
    """The checksums of a run's inputs, as the identity block of its output names them."""
    return {
        "scored_cells_sha256": sha(source["scored_cells"]), "private_prep_sha256": sha(source["private_prep"]),
        "family_ids_sha256": sha(source["family_ids"]), "state_archive_sha256": source["state_sha256"],
        "results_sha256": sha(source["results"]), "scoring_summary_sha256": sha(source["scoring_summary"]),
        **{f"generations_sha256_{model}": sha(source["answers"][model]) for model in MODELS}}


def checks_of_the_pair(source: dict, first: dict) -> dict:
    """Which run is which, from checksums alone. The first run's inputs are the files that the committed output
    of its step names in its identity block, under the first run's tag; that output has its pinned checksum (it
    is not read otherwise); and the run that is read as the rebuilt run has other scored cells, another private
    preparation and other answers than the first run."""
    checks: dict = dict.fromkeys(CHECKS_OF_THE_PAIR)
    checks["the_first_runs_committed_output_has_its_pinned_checksum"] = (
        sha(first["count_step_output"]) == first["expected_count_step_output_sha256"])
    if checks["the_first_runs_committed_output_has_its_pinned_checksum"]:
        committed = json.loads(first["count_step_output"])
        named = committed.get("identity") if isinstance(committed, dict) else None
        checks["the_first_runs_inputs_are_the_ones_its_committed_output_names"] = (
            isinstance(named, dict) and named.get("score_release") == first["score_release"]
            and named.get("inputs") == inputs_of(first))
    checks["the_rebuilt_runs_files_are_not_the_first_runs"] = (
        sha(source["scored_cells"]) != sha(first["scored_cells"])
        and sha(source["private_prep"]) != sha(first["private_prep"])
        and all(sha(source["answers"][model]) != sha(first["answers"][model]) for model in MODELS))
    return checks


def count_one_run(source: dict, *, rebuilt: bool = False, pair: dict | None = None) -> tuple[dict, set, dict | None]:
    """The five items of one run: the output document, the private strings it must not repeat, and what the
    repeat needs of the run (none when no number is given). `source` holds the bytes of the private files
    (`scored_cells`, `private_prep`, `family_ids`, `answers` by model), of `scoring_summary`, `results` and
    `amendment`, the committed records as read (`prompt_manifests`, `prep_summary`, `families_record`,
    `merge_records` by model), `state_sha256` with `expected_state_sha256`, `least_verdicts`, and `commit` and
    `score_release`. With `rebuilt` the run is read as the rebuild text reads the rebuilt run: `rebuild_text` is
    checked too, and a placebo without a donor is no cell. `pair` holds the checks of which run is which, made
    beforehand; when one of them does not hold, no private file is parsed and no number is given."""
    summary = json.loads(source["scoring_summary"])
    # none: not evaluated, because an earlier check failed
    checks: dict = dict.fromkeys((CHECKS + CHECKS_OF_THE_REBUILT_RUN) if rebuilt else CHECKS)
    checks["the_amendment_has_its_pinned_checksum"] = sha(source["amendment"]) == AMENDMENT_SHA256
    if rebuilt:
        checks["the_rebuild_text_has_its_pinned_checksum"] = sha(source["rebuild_text"]) == REBUILD_SHA256
        checks.update(pair or {})
    checks["the_scored_cells_are_the_ones_the_scoring_summary_names"] = (
        sha(source["scored_cells"]) == summary.get("scored_cells_sha256"))
    checks["the_results_file_is_the_one_the_scoring_summary_names"] = (
        sha(source["results"]) == summary.get("results_sha256"))
    checks["the_private_preparation_is_the_one_the_prompt_manifest_names"] = (
        sha(source["private_prep"]) == source["prompt_manifests"].get("private_prep_sha256"))
    checks["the_family_ids_are_the_ones_the_families_record_names"] = (
        sha(source["family_ids"]) == source["families_record"].get("family_ids_sha256"))
    checks["the_state_archive_has_its_pinned_checksum"] = source["state_sha256"] == source["expected_state_sha256"]
    checks["the_answers_are_the_ones_the_merge_records_name"] = all(
        sha(source["answers"][model]) == source["merge_records"][model].get("generations_sha256") for model in MODELS)

    private: set = set()
    document = {
        "what": WHAT_REBUILT if rebuilt else WHAT,
        "identity": {
            "amendment_sha256": sha(source["amendment"]), "script_sha256": sha(Path(__file__).read_bytes()),
            "commit": source["commit"], "score_release": source["score_release"], "inputs": inputs_of(source)},
        "checks": checks,
    }
    if rebuilt:
        document["identity"]["rebuild_text_sha256"] = sha(source["rebuild_text"])

    def no_number():
        document.update(status=NOT_COMPUTED, every_check_holds=False)
        return document, private, None

    # the cells: read only when they, the results file and the preparation are the bound files
    gate = CHECKS_OF_THE_FILES + (CHECKS_OF_THE_REBUILT_FILES if rebuilt else ()) + tuple(pair or ())
    if not all(checks[name] for name in gate):
        return no_number()
    scored, prep, results = (json.loads(source[name]) for name in ("scored_cells", "private_prep", "results"))
    private.update(strings_of(scored), strings_of(prep))
    candidates = {(str(c.get("task_id")), c.get("module_sha256")): c for c in scored["candidates"]}
    checks["the_cells_were_scored_from_the_answers_the_merge_records_name"] = (
        scored["public"].get("answer_merge_manifest_sha256")
        == answers_digest(summary.get("image_id"), scored["cells"], source["merge_records"]))
    checks["every_arm_of_both_models_has_one_cell_for_each_task"] = one_cell_for_each_task(
        scored["cells"], prep["cells"], int(source["prep_summary"]["eligible"]))
    checks["every_cell_has_a_prompt_and_a_known_outcome"] = all(
        is_a_sound_cell(cell, rebuilt) for cell in scored["cells"])
    checks["every_cell_has_its_scored_candidate"] = all(
        has_its_candidate(cell, candidates) for cell in scored["cells"]
        if not (rebuilt and is_without_a_placebo(cell)))
    if rebuilt:                     # the public summary counts them under the bound code's own word
        checks["the_placebos_without_a_donor_are_the_ones_the_preparation_names"] = (
            placebos_without_a_donor_are_the_prepared_ones(scored["cells"], prep["cells"],
                                                           source["prep_summary"].get(NO_PLACEBO)))
    if not all(checks[name] for name in CHECKS_OF_THE_SHAPE + (CHECKS_OF_THE_REBUILT_SHAPE if rebuilt else ())):
        return no_number()
    # A placebo without a donor is no cell of an item (rebuild text, section 4). In the first run's reading no
    # such cell comes this far.
    cells = {model: {(str(c["task_id"]), str(c["arm"])): c for c in scored["cells"]
                     if str(c["model"]) == model and c["outcome"] != NO_PLACEBO} for model in MODELS}
    checks["every_arm_of_both_models_has_the_verdicts_of_a_complete_run"] = has_the_verdicts_of_a_complete_run(
        scored["cells"], int(source["least_verdicts"]))
    published = results.get("contrasts", {})
    checks["the_frozen_eight_recomputed_from_the_cells_equal_the_results_file"] = all(
        same_as_published(contrast_line(cells[model], contrast), published.get(model, {}).get(contrast))
        for model in MODELS for contrast in FROZEN_EIGHT)
    if not all(checks[name] for name in CHECKS_OF_THE_RUN):
        return no_number()

    # the checks of single items; again a private file is read only when it is the bound one
    tasks = {task for task, _arm in cells[MODELS[0]]}
    family_of: dict = {}
    if checks["the_family_ids_are_the_ones_the_families_record_names"]:
        family_ids = json.loads(source["family_ids"])
        private.update(strings_of(family_ids))
        family_of = family_ids.get("ndonnxeval", {}).get("family_of", {})
        checks["the_family_map_holds_every_task"] = isinstance(family_of, dict) and all(task in family_of for task in tasks)
    truth = prep["recall_ground_truth"]
    checks["the_stored_parameter_names_are_the_preparations_reading"] = all(
        list(row["parameter_names"]) == prepare._signature_parameters(str(row["signature"])) for row in truth)
    answers: dict = {}
    answered: dict = {}
    if checks["the_answers_are_the_ones_the_merge_records_name"]:
        answers = {model: [json.loads(line) for line in source["answers"][model].split(b"\n") if line.strip()]
                   for model in MODELS}
        private.update(strings_of(answers))
        checks["every_prompt_has_one_answer_with_a_known_finish_reason"] = all(
            answers_are_usable(answers[model], cells[model]) for model in MODELS)
        answered = {model: probe_answers(prep["recall_prompt_map"], answers[model], model) for model in MODELS}
        probe_ids = {str(row["probe_id"]) for row in truth}
        checks["every_probe_item_has_one_answer"] = all(
            answered[model] is not None and set(answered[model]) == probe_ids for model in MODELS)
        if checks["every_probe_item_has_one_answer"]:
            checks["the_probe_recomputed_over_all_items_equals_the_results_file"] = all(
                same_numbers(score_and_analyse.score_recall_probe(
                    [{"model": model, "probe_id": probe_id, "response": text}
                     for probe_id, text in answered[model].items()], truth).get(model, {}),
                    results.get("recall_probe", {}).get(model, {}).get(model))
                for model in MODELS)

    models = {}
    for model in MODELS:
        finish = {row.get("prompt_hash"): row.get("finish_reason") for row in answers.get(model, [])}
        models[model] = {
            ITEM_1: placebo_against_no_context(cells[model]),
            ITEM_2: item(checks, CHECKS_OF_THE_FAMILIES, lambda: families_as_groups(cells[model], family_of)),
            ITEM_3: no_verdict_as_failure(cells[model]),
            ITEM_4: {
                AT_THE_LIMIT: item(checks, CHECKS_OF_THE_ANSWERS, lambda: answers_at_the_limit(cells[model], finish)),
                NAMES_AN_ERROR: complete_modules_naming_an_error(cells[model], candidates),
                SHARE_ONE_PROMPT: tasks_sharing_one_prompt(cells[model]),
            },
            ITEM_5: item(checks, CHECKS_OF_THE_PROBE, lambda: recall_probe(truth, answered[model], model)),
        }
    document["models"] = models
    return document, private, {
        "cells": cells,
        "probes": {model: {row["prompt_hash"] for row in prep["recall_prompt_map"] if str(row["model"]) == model}
                   for model in MODELS},
        "texts": {model: {row.get("prompt_hash"): hosted_bridge._response_text(row) for row in answers.get(model, [])}
                  for model in MODELS},
        "without_a_placebo": {model: tasks_without_a_placebo(scored["cells"], model) for model in MODELS},
    }


def add_what_the_rebuild_text_adds(document: dict, private: set, parts: dict, first: dict) -> None:
    """For each model of the rebuilt run: the tasks without a placebo, and the repeat of rule 7. The first run is
    read by this same code from its own inputs. Its five items are compared with the committed output of its
    step and are not printed again."""
    checks = document["checks"]
    first_document, first_private, first_parts = count_one_run(first)
    private.update(first_private)
    if first_parts is not None:
        finish(first_document)
    checks["every_check_of_the_first_run_holds_here"] = first_document["every_check_holds"] is True
    if checks["every_check_of_the_first_run_holds_here"]:
        # its checksum held before anything was parsed (the checks of the pair), so the committed output is read
        committed = json.loads(first["count_step_output"])
        checks["the_first_runs_step_recomputed_here_equals_its_committed_output"] = same_values(
            {key: first_document[key] for key in COMPARED_WITH_THE_COMMITTED_OUTPUT},
            {key: committed.get(key) for key in COMPARED_WITH_THE_COMMITTED_OUTPUT})
        checks["every_prompt_has_one_outcome_in_each_run"] = one_outcome_for_each_prompt_in_each_run(first_parts, parts)
    for model in MODELS:
        document["models"][model][ADDITIONS] = {
            NO_PLACEBO_COUNT: parts["without_a_placebo"][model],
            REPEAT: item(checks, CHECKS_OF_THE_REPEAT, lambda: repeat_on_shared_prompts(
                {name: first_parts[name][model] for name in ("cells", "probes", "texts")},
                {name: parts[name][model] for name in ("cells", "probes", "texts")})),
        }


def finish(document: dict) -> None:
    """The status of an output whose items are given: computed when every check holds, in part otherwise."""
    every = all(value is True for value in document["checks"].values())
    document.update(status=COMPUTED if every else IN_PART, every_check_holds=every)


def compute(source: dict) -> tuple[dict, set]:
    """The output document and the private strings it must not repeat. Without `first_run` in `source` the run is
    read as the first run was: the five items and nothing else. With the first run's inputs in `first_run` (and
    `rebuild_text`) it is read as the rebuilt run, and the additions of the rebuild text's section 4 are given."""
    first = source.get("first_run")
    if first is None:
        document, private, parts = count_one_run(source)
    else:
        document, private, parts = count_one_run(source, rebuilt=True, pair=checks_of_the_pair(source, first))
        document["identity"]["first_run"] = {
            "score_release": first["score_release"], "inputs": inputs_of(first),
            "count_step_output_sha256": sha(first["count_step_output"])}
    if parts is None:
        return document, private
    if first is not None:
        add_what_the_rebuild_text_adds(document, private, parts, first)
    finish(document)
    return document, private


# reading
class Hashing:
    """A stream that also hashes what is read through it."""

    def __init__(self, stream):
        self.stream, self.total = stream, hashlib.sha256()

    def read(self, size: int = -1) -> bytes:
        data = self.stream.read(size)
        self.total.update(data)
        return data


def read_members(path, wanted: set) -> tuple[dict, str]:
    """One pass over a gzip tar that may be a pipe: the bytes of the wanted members, which are kept in memory
    only, and the checksum of the whole stream. Every other member passes by unparsed."""
    kept = {}
    with open(path, "rb") as raw:
        stream = Hashing(raw)
        with tarfile.open(fileobj=stream, mode="r|gz") as tar:
            for member in tar:
                if member.isfile() and member.name in wanted:
                    kept[member.name] = tar.extractfile(member).read()
        while stream.read(1 << 20):          # what follows the last member, so that the checksum is the file's
            pass
    if set(kept) != set(wanted):
        refuse("an archive does not hold the file that the step reads")
    return kept, stream.total.hexdigest()


def load(args) -> dict:
    read_json = lambda path: json.loads(Path(path).read_text(encoding="utf-8"))     # noqa: E731
    scored, _ = read_members(args.scored_cells, {"scored_cells.json"})
    prepared, _ = read_members(args.private_prep, {"private_prep.json"})
    state, state_sha256 = read_members(args.state, {"families/family_ids.json"})
    records, release = Path(args.records_dir), Path(args.score_release_dir)
    source = {
        "scored_cells": scored["scored_cells.json"], "private_prep": prepared["private_prep.json"],
        "family_ids": state["families/family_ids.json"], "state_sha256": state_sha256,
        "expected_state_sha256": args.state_sha256, "least_verdicts": args.least_verdicts,
        "answers": {model: gzip.decompress((Path(args.answers_dir) / f"generations_{model}.jsonl.gz").read_bytes())
                    for model in MODELS},
        "scoring_summary": (release / "scoring_summary.json").read_bytes(),
        "results": (release / "RESULTS.json").read_bytes(),
        "amendment": Path(args.amendment).read_bytes(),
        "prompt_manifests": read_json(records / "prompt_manifests.json"),
        "prep_summary": read_json(records / "prep_summary.json"),
        "merge_records": {model: read_json(records / f"merged_{model}.json") for model in MODELS},
        "families_record": read_json(args.families_record),
        "commit": args.commit, "score_release": args.score_release,
    }
    if args.first_scored_cells is None:
        return source
    # The rebuilt run: the first run's own inputs beside it. The amendment, the family record, the state archive
    # and the least number of verdicts are the same for both runs.
    first_scored, _ = read_members(args.first_scored_cells, {"scored_cells.json"})
    first_prepared, _ = read_members(args.first_private_prep, {"private_prep.json"})
    first_records, first_release = Path(args.first_records_dir), Path(args.first_score_release_dir)
    first = dict(source)
    first.update({
        "scored_cells": first_scored["scored_cells.json"], "private_prep": first_prepared["private_prep.json"],
        "answers": {model: gzip.decompress((Path(args.first_answers_dir) / f"generations_{model}.jsonl.gz").read_bytes())
                    for model in MODELS},
        "scoring_summary": (first_release / "scoring_summary.json").read_bytes(),
        "results": (first_release / "RESULTS.json").read_bytes(),
        "prompt_manifests": read_json(first_records / "prompt_manifests.json"),
        "prep_summary": read_json(first_records / "prep_summary.json"),
        "merge_records": {model: read_json(first_records / f"merged_{model}.json") for model in MODELS},
        "score_release": args.first_score_release,
        "count_step_output": Path(args.first_count_step_output).read_bytes(),
        "expected_count_step_output_sha256": args.first_count_step_output_sha256,
    })
    source.update(rebuild_text=Path(args.rebuild_text).read_bytes(), first_run=first)
    return source


FIRST_RUN_ARGUMENTS = ("rebuild_text", "first_scored_cells", "first_private_prep", "first_answers_dir",
                       "first_score_release_dir", "first_records_dir", "first_score_release",
                       "first_count_step_output", "first_count_step_output_sha256")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--scored-cells", required=True, help="the decrypted exp_scored_cells.tar.gz, a file or a pipe")
    parser.add_argument("--private-prep", required=True, help="the decrypted exp_private_prep.tar.gz, a file or a pipe")
    parser.add_argument("--state", required=True, help="the decrypted feasibility state.tar.gz, a file or a pipe")
    parser.add_argument("--state-sha256", required=True, help="the pinned checksum of the decrypted state archive")
    parser.add_argument("--least-verdicts", required=True, type=int,
                        help="the verdicts that every arm of both models needs for a complete run (section 6.5)")
    parser.add_argument("--answers-dir", required=True, help="the folder with generations_<model>.jsonl.gz")
    parser.add_argument("--score-release-dir", required=True, help="the folder with scoring_summary.json and RESULTS.json")
    parser.add_argument("--records-dir", required=True, help="the committed merge records, prompt manifest and summary")
    parser.add_argument("--families-record", required=True, help="the committed families.json")
    parser.add_argument("--amendment", required=True, help="EXPERIMENT_AMENDMENT_2026-12-03.md")
    parser.add_argument("--score-release", required=True, help="the tag of the scoring run's release")
    parser.add_argument("--commit", required=True, help="the commit this step runs at")
    parser.add_argument("--out", required=True, help="where the output is written")
    both = parser.add_argument_group(
        "the rebuilt run", "Given together or not at all. With them the run is read as the rebuilt run "
        "(EXPERIMENT_REBUILD_2026-12-03.md, section 4), and these are the first run's own inputs.")
    both.add_argument("--rebuild-text", help="EXPERIMENT_REBUILD_2026-12-03.md")
    both.add_argument("--first-scored-cells", help="the first run's decrypted exp_scored_cells.tar.gz, a file or a pipe")
    both.add_argument("--first-private-prep", help="the first run's decrypted exp_private_prep.tar.gz, a file or a pipe")
    both.add_argument("--first-answers-dir", help="the folder with the first run's generations_<model>.jsonl.gz")
    both.add_argument("--first-score-release-dir", help="the folder with the first run's scoring_summary.json and RESULTS.json")
    both.add_argument("--first-records-dir", help="the first run's committed merge records, prompt manifest and summary")
    both.add_argument("--first-score-release", help="the tag of the first run's scoring release")
    both.add_argument("--first-count-step-output", help="the committed output of the first run's count-only step")
    both.add_argument("--first-count-step-output-sha256", help="the pinned checksum of that committed output")
    args = parser.parse_args(argv)
    given = [getattr(args, name) is not None for name in FIRST_RUN_ARGUMENTS]
    if any(given) and not all(given):
        parser.error("the arguments of the rebuilt run are given together or not at all")
    try:
        document, private = compute(load(args))
        text = guarded_text(document, private)
    except SystemExit as refused:                   # a guard's own fixed sentence
        print(f"stopped: {refused}", file=sys.stderr)
        return 1
    except Exception as error:                      # its text may carry anything: only its class is printed
        print(f"stopped: an unexpected {type(error).__name__}", file=sys.stderr)
        return 2
    Path(args.out).write_text(text, encoding="utf-8")
    return 0 if document["every_check_holds"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
