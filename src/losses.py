"""Loss functions and output-layer gradients in pure NumPy (UCS551 Task 5)."""

from __future__ import annotations

import numpy as np

EPS = 1e-12


def to_one_hot(y: np.ndarray, num_classes: int, dtype=np.float64) -> np.ndarray:
    """Convert integer class indices (B,) to one-hot matrix (B, C)."""
    y_arr = np.asarray(y)
    if y_arr.ndim == 2:
        return y_arr.astype(dtype)
    one_hot = np.zeros((y_arr.shape[0], num_classes), dtype=dtype)
    one_hot[np.arange(y_arr.shape[0]), y_arr.astype(int)] = 1.0
    return one_hot


def categorical_cross_entropy(y_true_onehot: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean categorical cross-entropy over mini-batch of size B."""
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    batch_size = y_true_onehot.shape[0]
    return float(-np.sum(y_true_onehot * np.log(p)) / batch_size)


def binary_cross_entropy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Mean binary cross-entropy over mini-batch of size B."""
    y = y_true.reshape(y_pred.shape)
    p = np.clip(y_pred, EPS, 1.0 - EPS)
    return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))


def output_layer_gradient(
    y_true_prepared: np.ndarray, y_pred: np.ndarray, loss_name: str
) -> np.ndarray:
    """Combined activation + loss gradient dZ_L averaged over mini-batch size B.

    - softmax + categorical_cross_entropy: (Y_hat - Y_onehot) / B
    - sigmoid + binary_cross_entropy:      (Y_hat - Y) / B
    """
    batch_size = y_true_prepared.shape[0]
    key = loss_name.lower()
    if key in ("cce", "categorical_cross_entropy"):
        return (y_pred - y_true_prepared) / batch_size
    if key in ("bce", "binary_cross_entropy"):
        return (y_pred - y_true_prepared.reshape(y_pred.shape)) / batch_size
    raise ValueError(f"Unsupported loss '{loss_name}'.")
