import math

import numpy as np
import pytest

from medscreen.metrics import (
    bootstrap_intervals,
    classification_metrics,
    outcomes,
    predictive_values,
    ranking_metrics,
    threshold_for_recall,
)

Y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1])
P = np.array([0.1, 0.2, 0.6, 0.7, 0.3, 0.55, 0.8, 0.9, 0.95])


def test_hand_counted_confusion():
    m = classification_metrics(Y, P, 0.5)
    assert (m["tp"], m["fp"], m["fn"], m["tn"]) == (4, 2, 1, 2)
    assert m["recall"] == 4 / 5 and m["specificity"] == 2 / 4
    assert m["precision"] == 4 / 6 and m["f1"] == pytest.approx(8 / 11)
    assert m["accuracy"] == 6 / 9


def test_undefined_ratios_are_nan_not_zero():
    m = classification_metrics(Y, P, 2.0)
    assert m["recall"] == 0 and math.isnan(m["precision"])


def test_threshold_is_the_highest_that_meets_the_target():
    t = threshold_for_recall(Y, P, 0.8)
    assert t == 0.55
    assert classification_metrics(Y, P, t)["recall"] >= 0.8
    assert classification_metrics(Y, P, t + 1e-6)["recall"] < 0.8
    assert threshold_for_recall(Y, P, 1.0) == 0.3


def test_outcomes_agree_with_counts():
    assert outcomes(Y, P, 0.5).tolist() == ["TN", "TN", "FP", "FP", "FN", "TP", "TP", "TP", "TP"]


def test_ranking_metrics():
    assert ranking_metrics(Y, Y.astype(float))["roc_auc"] == 1
    assert math.isnan(ranking_metrics(np.ones(3), P[:3])["roc_auc"])


def test_predictive_values_by_hand():
    """1,000 people, 5% ill, 90% recall, 80% specificity -> 45 true flags, 190 false ones."""
    v = predictive_values(0.9, 0.8, 0.05)
    assert v["ppv"] == pytest.approx(45 / 235) and v["npv"] == pytest.approx(760 / 765)
    assert v["missed_per_1000"] == pytest.approx(5) and v["false_alarms_per_1000"] == pytest.approx(190)


def test_bootstrap_resamples_patients_not_images():
    rng = np.random.default_rng(0)
    y = np.repeat(rng.integers(0, 2, 30), 10)
    p = np.repeat(rng.random(30), 10)  # ten identical images per patient
    by_patient = bootstrap_intervals(y, p, np.repeat(np.arange(30), 10), 0.5, 200, 0)["accuracy"]
    by_image = bootstrap_intervals(y, p, np.arange(300), 0.5, 200, 0)["accuracy"]
    assert by_patient[1] - by_patient[0] > 2 * (by_image[1] - by_image[0])
