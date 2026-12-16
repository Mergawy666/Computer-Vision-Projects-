"""Screening metrics. PNEUMONIA (label 1) is the positive class throughout."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def _ratio(a: float, b: float) -> float:
    return float(a / b) if b else float("nan")


def classification_metrics(y: np.ndarray, p: np.ndarray, threshold: float) -> dict:
    y, flagged = np.asarray(y).astype(bool), np.asarray(p) >= threshold
    tp, fp = int((flagged & y).sum()), int((flagged & ~y).sum())
    fn, tn = int((~flagged & y).sum()), int((~flagged & ~y).sum())
    return {
        "threshold": float(threshold),
        "tp": tp, "fp": fp, "fn": fn, "tn": tn,
        "recall": _ratio(tp, tp + fn),
        "specificity": _ratio(tn, tn + fp),
        "precision": _ratio(tp, tp + fp),
        "f1": _ratio(2 * tp, 2 * tp + fp + fn),
        "accuracy": _ratio(tp + tn, len(y)),
    }  # fmt: skip


def ranking_metrics(y: np.ndarray, p: np.ndarray) -> dict:
    if len(np.unique(y)) < 2:
        return {"roc_auc": float("nan"), "average_precision": float("nan")}
    return {"roc_auc": float(roc_auc_score(y, p)), "average_precision": float(average_precision_score(y, p))}


def threshold_for_recall(y: np.ndarray, p: np.ndarray, target: float) -> float:
    """Highest threshold that still flags at least ``target`` of the positives.

    Highest, because every step up removes false alarms at no cost to the target.
    """
    positives = np.sort(np.asarray(p)[np.asarray(y) == 1])[::-1]
    if not len(positives):
        raise ValueError("Need at least one positive to choose a threshold")
    needed = int(np.ceil(target * len(positives) - 1e-9))
    return float(positives[max(needed, 1) - 1])


def bootstrap_intervals(y, p, patients, threshold: float, samples: int, seed: int) -> dict:
    """95% intervals from resampling *patients*, since one patient can have many images."""
    y, p = np.asarray(y), np.asarray(p)
    _, group = np.unique(np.asarray(patients), return_inverse=True)
    members = [np.flatnonzero(group == g) for g in range(group.max() + 1)]
    rng = np.random.default_rng(seed)
    keys = ("recall", "specificity", "precision", "f1", "accuracy", "roc_auc", "average_precision")
    draws = {k: [] for k in keys}
    for _ in range(samples):
        idx = np.concatenate([members[g] for g in rng.integers(0, len(members), len(members))])
        result = classification_metrics(y[idx], p[idx], threshold) | ranking_metrics(y[idx], p[idx])
        for k in keys:
            draws[k].append(result[k])
    return {k: [float(v) for v in np.nanpercentile(d, [2.5, 97.5])] for k, d in draws.items()}


def predictive_values(recall: float, specificity: float, prevalence: float) -> dict:
    """Bayes' rule: what a flag is worth where the disease is this common."""
    true_pos, false_pos = recall * prevalence, (1 - specificity) * (1 - prevalence)
    true_neg, false_neg = specificity * (1 - prevalence), (1 - recall) * prevalence
    return {
        "prevalence": prevalence,
        "ppv": _ratio(true_pos, true_pos + false_pos),
        "npv": _ratio(true_neg, true_neg + false_neg),
        "missed_per_1000": 1000 * false_neg,
        "false_alarms_per_1000": 1000 * false_pos,
    }


def outcomes(y: np.ndarray, p: np.ndarray, threshold: float) -> np.ndarray:
    """Label each case TP, FP, FN or TN."""
    flagged, y = np.asarray(p) >= threshold, np.asarray(y).astype(bool)
    return np.where(flagged, np.where(y, "TP", "FP"), np.where(y, "FN", "TN"))
