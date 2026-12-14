import pytest

from analysis.gitchameleon.analyse_u import contrast


def compare(pairs):
    tasks = [{"task_id": str(i), "group_id": str(i // 2)} for i in range(len(pairs))]
    cells = {}
    for i, pair in enumerate(pairs):
        for condition, (module, passed) in zip(("D", "P"), pair):
            cells[str(i), condition] = {
                "module_sha256": module,
                "status": "scored" if passed is not None else "unavailable",
                "passed": passed,
            }
    return contrast(cells, tasks, "D", "P")


def test_identical_modules_are_ties_even_when_execution_failed():
    result = compare([(("same", None), ("same", None)), (("a", True), ("b", False))])
    assert result["n"] == 2
    assert result["groups"] == 1
    assert result["diff_pp"] == 50
    assert result["unscored_pairs"] == []


def test_unscored_distinct_modules_only_affect_bounds():
    result = compare([(("a", False), ("b", True)), (("c", True), ("d", False)), (("e", None), ("f", False))])
    assert result["n"] == 2
    assert result["fixes"] == result["breaks"] == 1
    assert result["unscored_pairs"] == ["2"]
    assert result["bounds_pp"] == pytest.approx([-100 / 3, 100 / 3])
