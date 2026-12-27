"""Shared evaluation metrics helper for both ML and Scratch DNN models (Task 9)."""

from __future__ import annotations

from typing import Dict

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_proba: np.ndarray,
) -> Dict[str, float]:
    """Compute all required Task 9 metrics on a consistent label set."""
    y_t = np.asarray(y_true).astype(int)
    y_p = np.asarray(y_pred).astype(int)
    probs = np.asarray(y_proba, dtype=np.float64)

    return {
        "accuracy": float(accuracy_score(y_t, y_p)),
        "macro_precision": float(precision_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_precision": float(precision_score(y_t, y_p, average="weighted", zero_division=0)),
        "macro_recall": float(recall_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_recall": float(recall_score(y_t, y_p, average="weighted", zero_division=0)),
        "macro_f1": float(f1_score(y_t, y_p, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_t, y_p, average="weighted", zero_division=0)),
        "ovr_roc_auc_macro": float(roc_auc_score(y_t, probs, multi_class="ovr", average="macro")),
        "ovr_roc_auc_weighted": float(roc_auc_score(y_t, probs, multi_class="ovr", average="weighted")),
    }


def compute_confusion(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int = 6) -> np.ndarray:
    return confusion_matrix(y_true, y_pred, labels=list(range(num_classes)))
