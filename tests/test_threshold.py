import numpy as np
import pytest

from src.evaluate import apply_threshold, choose_threshold, classification_metrics, expected_cost


def test_apply_threshold_is_inclusive():
    assert list(apply_threshold([0.2, 0.5, 0.7], 0.5)) == [0, 1, 1]


def test_classification_metrics_counts():
    y = [0, 0, 1, 1]
    scores = [0.1, 0.6, 0.4, 0.9]
    m = classification_metrics(y, scores, 0.5)
    assert (m["tp"], m["fp"], m["tn"], m["fn"]) == (1, 1, 1, 1)
    assert m["precision"] == pytest.approx(0.5)
    assert m["recall"] == pytest.approx(0.5)


def test_expected_cost_weights_false_positives():
    y = [0, 1]
    # Both wrong: one FP (ham scored 0.9) and one FN (spam scored 0.1).
    assert expected_cost(y, [0.9, 0.1], 0.5, fp_cost=5, fn_cost=1) == 6
    assert expected_cost(y, [0.9, 0.1], 0.5, fp_cost=1, fn_cost=1) == 2


def test_choose_threshold_separable_data():
    y = np.array([0, 0, 0, 1, 1, 1])
    scores = np.array([0.1, 0.2, 0.3, 0.7, 0.8, 0.9])
    t = choose_threshold(y, scores, thresholds=np.arange(0.05, 0.96, 0.05))
    assert 0.3 < t <= 0.7
    assert expected_cost(y, scores, t) == 0


def test_costly_false_positives_push_threshold_up():
    # A ham message at 0.6 and a spam message at 0.55 overlap. With equal costs
    # any threshold up to 0.55 is as good as one above 0.6; with FPs at 5x the
    # cost, the best threshold must sit above the ham message.
    y = np.array([0, 0, 1, 1])
    scores = np.array([0.1, 0.6, 0.55, 0.9])
    grid = np.round(np.arange(0.05, 0.96, 0.05), 2)
    t_costly = choose_threshold(y, scores, grid, fp_cost=5, fn_cost=1)
    assert t_costly > 0.6
    assert classification_metrics(y, scores, t_costly)["fp"] == 0
    t_cheap = choose_threshold(y, scores, grid, fp_cost=1, fn_cost=5)
    assert t_cheap <= 0.55
    assert classification_metrics(y, scores, t_cheap)["fn"] == 0
