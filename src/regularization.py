"""Regularization & generalization utilities in pure NumPy (UCS551 Task 8).

CRITICAL SCALING CONVENTION:
  L1 and L2 penalties and gradients ALWAYS divide by N_train (the total training
  set size), NOT the mini-batch size B! That keeps regularization strength fixed
  across Batch GD (B=N_train), Mini-Batch GD (B=k), SGD (B=1), and batch-size sweeps.

  - L1 loss:  +(l1_lambda / N_train) * sum(|W_l|)
  - L1 grad:  +(l1_lambda / N_train) * sign(W_l)
  - L2 loss:  +(l2_lambda / (2 * N_train)) * sum(W_l^2)
  - L2 grad:  +(l2_lambda / N_train) * W_l
  - Biases b_l are NEVER regularized.
"""

from __future__ import annotations

import copy
from typing import Dict, Optional, Tuple

import numpy as np


def compute_reg_loss(
    params: Dict[str, np.ndarray],
    num_layers: int,
    n_train: int,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
) -> float:
    """Compute combined L1 + L2 penalty normalized by total training set size N_train."""
    if n_train <= 0:
        raise ValueError("n_train must be a positive integer.")
    if l1_lambda == 0.0 and l2_lambda == 0.0:
        return 0.0

    l1_sum = 0.0
    l2_sum = 0.0
    for l in range(1, num_layers + 1):
        W = params[f"W{l}"]
        if l1_lambda > 0.0:
            l1_sum += float(np.sum(np.abs(W)))
        if l2_lambda > 0.0:
            l2_sum += float(np.sum(W * W))

    loss = 0.0
    if l1_lambda > 0.0:
        loss += (l1_lambda / n_train) * l1_sum
    if l2_lambda > 0.0:
        loss += (l2_lambda / (2.0 * n_train)) * l2_sum
    return loss


def reg_weight_gradient(
    W: np.ndarray,
    n_train: int,
    l1_lambda: float = 0.0,
    l2_lambda: float = 0.0,
) -> np.ndarray:
    """Return L1 + L2 gradient contribution for weight matrix W (scaled by N_train)."""
    grad = np.zeros_like(W)
    if l1_lambda > 0.0:
        grad = grad + (l1_lambda / n_train) * np.sign(W)
    if l2_lambda > 0.0:
        grad = grad + (l2_lambda / n_train) * W
    return grad


def apply_inverted_dropout(
    A: np.ndarray,
    dropout_rate: float,
    rng: np.random.Generator,
    training: bool,
    fixed_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Apply inverted dropout during training; identity during val/test inference.

    Args:
        A: Activation matrix.
        dropout_rate: Probability p of dropping a neuron (0 <= p < 1).
        rng: NumPy Generator.
        training: If False or p == 0, return (A, None).
        fixed_mask: Optional pre-generated binary mask (used in gradient checking!).
    """
    if not training or dropout_rate <= 0.0:
        return A, None
    if dropout_rate >= 1.0:
        raise ValueError("dropout_rate must be in [0, 1).")

    keep_prob = 1.0 - dropout_rate
    if fixed_mask is not None:
        mask = fixed_mask.astype(A.dtype)
    else:
        mask = (rng.random(A.shape) < keep_prob).astype(A.dtype)
    return (A * mask) / keep_prob, mask


class EarlyStopping:
    """Monitors validation loss and restores the best weight snapshot."""

    def __init__(self, patience: int = 10, min_delta: float = 1e-4) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_loss = float("inf")
        self.best_epoch = 0
        self.best_params: Optional[Dict[str, np.ndarray]] = None
        self.counter = 0
        self.should_stop = False

    def step(
        self, val_loss: float, epoch: int, params: Dict[str, np.ndarray]
    ) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.best_epoch = epoch
            self.best_params = copy.deepcopy(params)
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop
