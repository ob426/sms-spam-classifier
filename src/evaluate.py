"""Metrics and cost-sensitive threshold selection."""

from __future__ import annotations

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

# A real message lost to the spam folder is treated as five times as costly as
# a spam message that slips through. See the README for the reasoning.
FP_COST = 5.0
FN_COST = 1.0


def apply_threshold(scores, threshold: float) -> np.ndarray:
    """Label as spam (1) when the score is at or above the threshold."""
    return (np.asarray(scores) >= threshold).astype(int)


def classification_metrics(y_true, scores, threshold: float) -> dict:
    """Precision, recall, F1 and PR-AUC for spam as the positive class, plus confusion counts."""
    y_true = np.asarray(y_true)
    y_pred = apply_threshold(scores, threshold)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "pr_auc": float(average_precision_score(y_true, scores)),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }


def expected_cost(y_true, scores, threshold: float, fp_cost: float = FP_COST, fn_cost: float = FN_COST) -> float:
    """Total misclassification cost at a threshold."""
    y_true = np.asarray(y_true)
    y_pred = apply_threshold(scores, threshold)
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    return fp_cost * fp + fn_cost * fn


def threshold_sweep(y_true, scores, thresholds=None, fp_cost: float = FP_COST, fn_cost: float = FN_COST):
    """Precision, recall and cost across a grid of thresholds (for plotting and tuning)."""
    if thresholds is None:
        thresholds = np.round(np.arange(0.05, 0.96, 0.01), 2)
    y_true = np.asarray(y_true)
    rows = []
    for t in thresholds:
        y_pred = apply_threshold(scores, t)
        rows.append(
            {
                "threshold": float(t),
                "precision": float(precision_score(y_true, y_pred, zero_division=0)),
                "recall": float(recall_score(y_true, y_pred, zero_division=0)),
                "cost": expected_cost(y_true, scores, t, fp_cost, fn_cost),
            }
        )
    return rows


def choose_threshold(y_true, scores, thresholds=None, fp_cost: float = FP_COST, fn_cost: float = FN_COST) -> float:
    """Threshold with the lowest expected cost.

    Ties are broken towards the higher threshold, i.e. the more conservative
    choice that flags fewer real messages.
    """
    sweep = threshold_sweep(y_true, scores, thresholds, fp_cost, fn_cost)
    best = min(sweep, key=lambda r: (r["cost"], -r["threshold"]))
    return best["threshold"]
