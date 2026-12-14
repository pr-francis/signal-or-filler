import pytest

from analysis.ndonnxeval.count_step.count_step import contrast_line
from analysis.ndonnxeval.experiment.score_and_analyse import _mcnemar_exact


@pytest.mark.parametrize(("fixes", "breaks", "p"), [(0, 0, 1), (4, 4, 1), (5, 0, 1 / 16), (1, 5, 14 / 64)])
def test_exact_two_sided_tail(fixes, breaks, p):
    assert _mcnemar_exact(fixes, breaks) == _mcnemar_exact(breaks, fixes) == p


def test_missing_verdict_is_distinct_from_absent_donor():
    cells = {
        (1, "D"): {"outcome": "pass"},
        (1, "P"): {"outcome": "timeout"},
        (2, "D"): {"outcome": "pass"},
        (2, "P"): {"outcome": "unavailable"},
        (3, "D"): {"outcome": "pass"},
    }
    paired = contrast_line(cells, "D-P")
    sensitivity = contrast_line(cells, "D-P", missing_as_failure=True, groups={1: "x", 2: "x", 3: "y"})
    assert paired["n_paired"] == paired["fixes"] == 1
    assert sensitivity["n_paired"] == sensitivity["fixes"] == 2
    assert sensitivity["groups"] == 1
