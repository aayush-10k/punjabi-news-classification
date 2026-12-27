"""Central finite-difference gradient checker for ScratchDNN (UCS551 Task 5 & 8).

Run directly:
  python -m src.grad_check
Verifies analytical backpropagation against numerical gradients in float64 across:
  - All 4 hidden activations: sigmoid, tanh, relu, leaky_relu
  - Both output/loss pairs: softmax+CCE (multi-class) and sigmoid+BCE (binary)
  - Multi-layer depth (3 hidden layers)
  - L1 regularization (with non-zero weights avoiding |w|=0 kink)
  - L2 regularization
  - L1 + L2 + inverted dropout (with fixed mask)
  - Explicit N_train != B scaling test (proves reg divides by N_train, NOT B!)
"""

from __future__ import annotations

from typing import Dict, Optional

import numpy as np

from src.dnn import ScratchDNN


def relative_error(a: np.ndarray, b: np.ndarray) -> float:
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(a) + np.linalg.norm(b)
    if den == 0.0:
        return 0.0
    return float(num / den)


def numerical_gradient_check(
    model: ScratchDNN,
    X: np.ndarray,
    y: np.ndarray,
    n_train: int,
    eps: float = 1e-6,
    fixed_dropout_masks: Optional[Dict[int, np.ndarray]] = None,
) -> float:
    """Return max relative error across all weights & biases."""
    y_prep = model._prepare_targets(y)
    is_train = fixed_dropout_masks is not None
    _, cache = model.forward(X, training=is_train, fixed_dropout_masks=fixed_dropout_masks)
    ana_grads = model.backward(y_prep, cache, n_train=n_train)

    max_err = 0.0
    for key, arr in model.params.items():
        num_grad = np.zeros_like(arr)
        it = np.nditer(arr, flags=["multi_index"], op_flags=["readwrite"])
        while not it.finished:
            idx = it.multi_index
            orig = arr[idx]

            arr[idx] = orig + eps
            y_plus, _ = model.forward(X, training=is_train, fixed_dropout_masks=fixed_dropout_masks)
            loss_plus = model.compute_loss(y_prep, y_plus, n_train=n_train, include_reg=True)

            arr[idx] = orig - eps
            y_minus, _ = model.forward(X, training=is_train, fixed_dropout_masks=fixed_dropout_masks)
            loss_minus = model.compute_loss(y_prep, y_minus, n_train=n_train, include_reg=True)

            arr[idx] = orig
            num_grad[idx] = (loss_plus - loss_minus) / (2.0 * eps)
            it.iternext()

        err = relative_error(ana_grads[key], num_grad)
        max_err = max(max_err, err)
    return max_err


def run_all_checks(tol: float = 1e-6) -> None:
    rng = np.random.default_rng(123)
    X_mc = rng.standard_normal((5, 6))
    y_mc = np.array([0, 2, 1, 3, 2])
    X_bin = rng.standard_normal((5, 6))
    y_bin = np.array([0, 1, 1, 0, 1])

    print("=== SCRATCH NUMPY DNN GRADIENT CHECKS (float64) ===")
    cases = [
        ("sigmoid + softmax/CCE [8,6]", dict(input_dim=6, hidden_dims=[8, 6], output_dim=4, activation="sigmoid", init="xavier"), X_mc, y_mc, 5, None),
        ("tanh + softmax/CCE [8,6]", dict(input_dim=6, hidden_dims=[8, 6], output_dim=4, activation="tanh", init="xavier"), X_mc, y_mc, 5, None),
        ("relu + softmax/CCE [8,6]", dict(input_dim=6, hidden_dims=[8, 6], output_dim=4, activation="relu", init="he"), X_mc, y_mc, 5, None),
        ("leaky_relu + softmax/CCE [8,6]", dict(input_dim=6, hidden_dims=[8, 6], output_dim=4, activation="leaky_relu", init="he"), X_mc, y_mc, 5, None),
        ("3-hidden-layer tanh [7,5,4]", dict(input_dim=6, hidden_dims=[7, 5, 4], output_dim=4, activation="tanh", init="xavier"), X_mc, y_mc, 5, None),
        ("binary sigmoid + BCE [6]", dict(input_dim=6, hidden_dims=[6], output_dim=1, activation="tanh", output_activation="sigmoid", loss="bce", init="xavier"), X_bin, y_bin, 5, None),
        ("L2 reg (N_train=50 != B=5)", dict(input_dim=6, hidden_dims=[6], output_dim=4, activation="tanh", init="xavier", l2_lambda=0.5), X_mc, y_mc, 50, None),
        ("L1 reg (N_train=50 != B=5)", dict(input_dim=6, hidden_dims=[6], output_dim=4, activation="tanh", init="xavier", l1_lambda=0.2), X_mc, y_mc, 50, None),
        ("L1+L2+Inverted Dropout (fixed mask)", dict(input_dim=6, hidden_dims=[6, 5], output_dim=4, activation="tanh", init="xavier", l1_lambda=0.1, l2_lambda=0.3, dropout_rate=0.3), X_mc, y_mc, 40, {1: (rng.random((5, 6)) >= 0.3).astype(np.float64), 2: (rng.random((5, 5)) >= 0.3).astype(np.float64)}),
    ]

    all_passed = True
    for name, kwargs, X, y, n_tr, masks in cases:
        model = ScratchDNN(seed=7, dtype=np.float64, **kwargs)
        # Ensure weights are strictly away from zero for L1 kink-free check
        if kwargs.get("l1_lambda", 0.0) > 0.0:
            for l in range(1, model.num_layers + 1):
                W = model.params[f"W{l}"]
                W[np.abs(W) < 1e-2] = 0.05
        err = numerical_gradient_check(model, X, y, n_train=n_tr, fixed_dropout_masks=masks)
        passed = err < tol
        all_passed = all_passed and passed
        print(f"  [{'PASS' if passed else 'FAIL'}] {name:<38} max_rel_err = {err:.3e}")

    assert all_passed, f"One or more gradient checks exceeded tolerance {tol}!"
    print(f"\nALL {len(cases)}/{len(cases)} GRADIENT CHECKS PASSED (tol={tol:.1e})!")


if __name__ == "__main__":
    run_all_checks()
