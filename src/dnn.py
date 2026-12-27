"""Configurable Deep Neural Network implemented from scratch in pure NumPy (UCS551 Task 5).

ZERO deep learning framework or autograd dependencies!
Supports:
  - Configurable hidden layers & neuron counts via hidden_dims (e.g. [128, 64])
  - Initializers: 'random', 'xavier', 'he'
  - Hidden activations: 'sigmoid', 'tanh', 'relu', 'leaky_relu'
  - Output activations: 'softmax' (multi-class) or 'sigmoid' (binary)
  - Losses: 'categorical_cross_entropy' ('cce') or 'binary_cross_entropy' ('bce')
  - Regularization: L1, L2 (both scaled by N_train, NOT batch size B!),
    inverted dropout (train only), early stopping (restores best weights)
  - Any optimizer from src/optimizers.py
"""

from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

from src.activations import (
    apply_hidden_activation,
    apply_hidden_derivative,
    apply_output_activation,
)
from src.initializers import initialize_parameters
from src.losses import (
    binary_cross_entropy,
    categorical_cross_entropy,
    output_layer_gradient,
    to_one_hot,
)
from src.optimizers import BaseOptimizer, make_optimizer
from src.regularization import (
    EarlyStopping,
    apply_inverted_dropout,
    compute_reg_loss,
    reg_weight_gradient,
)


def _macro_f1_numpy(y_true: np.ndarray, y_pred: np.ndarray, num_classes: int) -> float:
    """Pure NumPy macro F1 computation (keeps DNN module 100% framework-free)."""
    f1s = []
    for c in range(num_classes):
        tp = float(np.sum((y_true == c) & (y_pred == c)))
        fp = float(np.sum((y_true != c) & (y_pred == c)))
        fn = float(np.sum((y_true == c) & (y_pred != c)))
        denom = 2.0 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0.0 else 0.0)
    return float(np.mean(f1s))


class ScratchDNN:
    """Fully connected Deep Neural Network in pure NumPy."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: List[int],
        output_dim: int,
        activation: str = "relu",
        output_activation: str = "softmax",
        loss: str = "cce",
        init: str = "he",
        leaky_alpha: float = 0.01,
        l1_lambda: float = 0.0,
        l2_lambda: float = 0.0,
        dropout_rate: float = 0.0,
        seed: int = 42,
        dtype=np.float64,
    ) -> None:
        self.layer_dims = [int(input_dim)] + [int(h) for h in hidden_dims] + [int(output_dim)]
        self.num_layers = len(self.layer_dims) - 1
        self.output_dim = int(output_dim)
        self.activation = activation.lower()
        self.output_activation = output_activation.lower()
        self.loss_name = loss.lower()
        self.init_method = init.lower()
        self.leaky_alpha = float(leaky_alpha)
        self.l1_lambda = float(l1_lambda)
        self.l2_lambda = float(l2_lambda)
        self.dropout_rate = float(dropout_rate)
        self.seed = int(seed)
        self.dtype = dtype

        self.rng = np.random.default_rng(self.seed)
        self.params: Dict[str, np.ndarray] = initialize_parameters(
            self.layer_dims,
            method=self.init_method,
            seed=self.seed,
            dtype=self.dtype,
        )
        self.history: Dict[str, List[float]] = {}

    def get_params_copy(self) -> Dict[str, np.ndarray]:
        """Return a deep copy of current weights & biases (for controlled comparisons)."""
        return copy.deepcopy(self.params)

    def set_params(self, params: Dict[str, np.ndarray]) -> None:
        """Load a deep copy of weights & biases."""
        self.params = copy.deepcopy(params)

    def forward(
        self,
        X: np.ndarray,
        training: bool = False,
        fixed_dropout_masks: Optional[Dict[int, np.ndarray]] = None,
    ) -> Tuple[np.ndarray, Dict]:
        """Matrix forward propagation across all layers."""
        A = np.asarray(X, dtype=self.dtype)
        cache: Dict = {"A0": A}
        for l in range(1, self.num_layers):
            Z = A @ self.params[f"W{l}"] + self.params[f"b{l}"]
            A_act = apply_hidden_activation(Z, self.activation, leaky_alpha=self.leaky_alpha)
            fixed_mask = fixed_dropout_masks.get(l) if fixed_dropout_masks else None
            A, mask = apply_inverted_dropout(
                A_act,
                self.dropout_rate,
                self.rng,
                training=training,
                fixed_mask=fixed_mask,
            )
            cache[f"Z{l}"] = Z
            cache[f"A{l}"] = A
            cache[f"M{l}"] = mask

        Z_L = A @ self.params[f"W{self.num_layers}"] + self.params[f"b{self.num_layers}"]
        Y_hat = apply_output_activation(Z_L, self.output_activation)
        cache[f"Z{self.num_layers}"] = Z_L
        cache[f"A{self.num_layers}"] = Y_hat
        return Y_hat, cache

    def _prepare_targets(self, y: np.ndarray) -> np.ndarray:
        if self.loss_name in ("cce", "categorical_cross_entropy"):
            return to_one_hot(y, self.output_dim, dtype=self.dtype)
        return np.asarray(y, dtype=self.dtype).reshape(-1, self.output_dim)

    def compute_loss(
        self,
        y_true_prepared: np.ndarray,
        y_pred: np.ndarray,
        n_train: int,
        include_reg: bool = True,
    ) -> float:
        """Compute data loss (mean over batch B) + optional L1/L2 (scaled by N_train)."""
        if self.loss_name in ("cce", "categorical_cross_entropy"):
            data_loss = categorical_cross_entropy(y_true_prepared, y_pred)
        else:
            data_loss = binary_cross_entropy(y_true_prepared, y_pred)
        if include_reg and (self.l1_lambda > 0.0 or self.l2_lambda > 0.0):
            return data_loss + compute_reg_loss(
                self.params, self.num_layers, n_train, self.l1_lambda, self.l2_lambda
            )
        return data_loss

    def backward(
        self,
        y_true_prepared: np.ndarray,
        cache: Dict,
        n_train: int,
    ) -> Dict[str, np.ndarray]:
        """Manual backpropagation returning gradients dW1..dWL, db1..dbL."""
        grads: Dict[str, np.ndarray] = {}
        L = self.num_layers
        dZ = output_layer_gradient(y_true_prepared, cache[f"A{L}"], self.loss_name)

        for l in range(L, 0, -1):
            A_prev = cache[f"A{l - 1}"]
            W_l = self.params[f"W{l}"]
            grads[f"W{l}"] = A_prev.T @ dZ + reg_weight_gradient(
                W_l, n_train, self.l1_lambda, self.l2_lambda
            )
            grads[f"b{l}"] = np.sum(dZ, axis=0, keepdims=True)
            if l > 1:
                dA_prev = dZ @ W_l.T
                mask_prev = cache.get(f"M{l - 1}")
                if mask_prev is not None:
                    dA_prev = (dA_prev * mask_prev) / (1.0 - self.dropout_rate)
                dZ = dA_prev * apply_hidden_derivative(
                    cache[f"Z{l - 1}"], self.activation, leaky_alpha=self.leaky_alpha
                )
        return grads

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Y_hat, _ = self.forward(X, training=False)
        return Y_hat

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        if self.output_activation == "sigmoid" and self.output_dim == 1:
            return (probs.ravel() >= 0.5).astype(int)
        return np.argmax(probs, axis=1)

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None,
        optimizer: Optional[BaseOptimizer] = None,
        epochs: int = 50,
        batch_size: int = 32,
        shuffle: bool = True,
        early_stopping: Optional[EarlyStopping] = None,
        verbose: bool = False,
        log_every: int = 10,
    ) -> Dict[str, List[float]]:
        """Train network using mini-batch shuffling and record per-epoch metrics."""
        X_tr = np.asarray(X_train, dtype=self.dtype)
        y_tr_int = np.asarray(y_train).astype(int)
        y_tr_prep = self._prepare_targets(y_tr_int)
        n_train = X_tr.shape[0]
        eff_batch = max(1, min(int(batch_size), n_train))

        if optimizer is None:
            optimizer = make_optimizer("adam", lr=0.001)
        optimizer.reset()

        has_val = X_val is not None and y_val is not None
        if has_val:
            X_va = np.asarray(X_val, dtype=self.dtype)
            y_va_int = np.asarray(y_val).astype(int)
            y_va_prep = self._prepare_targets(y_va_int)

        history: Dict[str, List[float]] = {
            "train_loss": [],
            "train_data_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_macro_f1": [],
            "num_updates_cumulative": [],
            "epoch_time_s": [],
        }

        t_total0 = time.perf_counter()
        stopped_early = False
        best_epoch = epochs

        for epoch in range(1, epochs + 1):
            t_ep0 = time.perf_counter()
            if shuffle:
                perm = self.rng.permutation(n_train)
            else:
                perm = np.arange(n_train)

            for start in range(0, n_train, eff_batch):
                idx = perm[start : start + eff_batch]
                Xb = X_tr[idx]
                yb = y_tr_prep[idx]
                _, cache = self.forward(Xb, training=True)
                grads = self.backward(yb, cache, n_train=n_train)
                optimizer.update(self.params, grads)

            # Evaluate full train set cleanly in eval mode (no dropout noise!)
            tr_probs = self.predict_proba(X_tr)
            tr_preds = np.argmax(tr_probs, axis=1) if self.output_dim > 1 else (tr_probs.ravel() >= 0.5).astype(int)
            tr_data_loss = self.compute_loss(y_tr_prep, tr_probs, n_train=n_train, include_reg=False)
            tr_loss = self.compute_loss(y_tr_prep, tr_probs, n_train=n_train, include_reg=True)
            tr_acc = float(np.mean(tr_preds == y_tr_int))

            history["train_loss"].append(tr_loss)
            history["train_data_loss"].append(tr_data_loss)
            history["train_acc"].append(tr_acc)
            history["num_updates_cumulative"].append(optimizer.num_updates)

            if has_val:
                va_probs = self.predict_proba(X_va)
                va_preds = np.argmax(va_probs, axis=1) if self.output_dim > 1 else (va_probs.ravel() >= 0.5).astype(int)
                va_loss = self.compute_loss(y_va_prep, va_probs, n_train=n_train, include_reg=False)
                va_acc = float(np.mean(va_preds == y_va_int))
                va_f1 = _macro_f1_numpy(y_va_int, va_preds, max(self.output_dim, 2))
                history["val_loss"].append(va_loss)
                history["val_acc"].append(va_acc)
                history["val_macro_f1"].append(va_f1)

                if early_stopping is not None:
                    if early_stopping.step(va_loss, epoch, self.params):
                        stopped_early = True
                        best_epoch = early_stopping.best_epoch
                        if early_stopping.best_params is not None:
                            self.set_params(early_stopping.best_params)
                        history["epoch_time_s"].append(time.perf_counter() - t_ep0)
                        break

            history["epoch_time_s"].append(time.perf_counter() - t_ep0)
            if verbose and (epoch == 1 or epoch % log_every == 0 or epoch == epochs):
                msg = f"Epoch {epoch:3d}/{epochs} | tr_loss={tr_loss:.4f} tr_acc={tr_acc:.4f}"
                if has_val:
                    msg += f" | va_loss={history['val_loss'][-1]:.4f} va_acc={history['val_acc'][-1]:.4f} va_f1={history['val_macro_f1'][-1]:.4f}"
                print(msg)

        if early_stopping is not None and not stopped_early and early_stopping.best_params is not None:
            best_epoch = early_stopping.best_epoch
            self.set_params(early_stopping.best_params)

        self.total_train_time_s = time.perf_counter() - t_total0
        self.total_updates = optimizer.num_updates
        self.stopped_early = stopped_early
        self.best_epoch = best_epoch
        self.history = history
        return history

    def weight_sparsity(self, threshold: float = 1e-3) -> float:
        """Fraction of weights with |w| < threshold (useful for L1 analysis)."""
        total = 0
        near_zero = 0
        for l in range(1, self.num_layers + 1):
            W = self.params[f"W{l}"]
            total += W.size
            near_zero += int(np.sum(np.abs(W) < threshold))
        return float(near_zero / max(total, 1))

    def save_weights(self, path: Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, layer_dims=np.array(self.layer_dims), **self.params)

    def load_weights(self, path: Path) -> None:
        data = np.load(path)
        for key in list(self.params.keys()):
            self.params[key] = data[key].astype(self.dtype)
