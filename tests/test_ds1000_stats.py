import numpy as np
import pytest

from analysis.ds1000.n_stats import content, holm, paired_values, room


def test_content_weights_problems_equally_after_matching():
    real = np.array([[1, 0], [0, 1], [1, 1]])
    filler = np.array([[0, 1], [1, 1], [0, 0]])
    keep = np.array([[True, False], [True, True], [False, False]])
    result = content(real, filler, np.arange(3), mask=keep, reps=100)
    assert result["n"] == 2
    assert result["missing"] == 1
    assert result["diff_pp"] == 25


def test_coverage_counts_each_rescue_once_and_keeps_baseline_passes():
    baseline = np.array([1, 0, 0, 0])
    real = np.array([[0, 0], [1, 1], [1, 0], [0, 0]])
    filler = np.array([[1, 1], [0, 0], [0, 0], [1, 0]])
    result = room(baseline, real, filler, np.arange(4), reps=100)
    assert result["room_real_pp"] == 50
    assert result["room_placebo_pp"] == 25
    assert result["diff_pp"] == 25


def test_opposite_changes_in_one_origin_cancel_in_every_draw():
    result = paired_values([1, 0, 0], [0, 1, 0], ["a", "a", "b"], reps=100)
    assert result["groups"] == 2
    assert result["ci_pp"] == [0, 0]
    assert result["p_signflip"] == 1


def test_holm_preserves_input_order_and_ties():
    assert holm([0.8, 0.02, 0.01, 0.02]) == pytest.approx([0.8, 0.06, 0.04, 0.06])
