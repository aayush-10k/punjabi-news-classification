"""Standalone optimization algorithms in pure NumPy (UCS551 Deliverable #7 / Task 6).

Implements all 6 required optimizers sharing a unified update(params, grads) API:
  1. BatchGD       — Full-batch gradient descent (used with batch_size = N_train)
  2. SGD           — Stochastic gradient descent (used with batch_size = 1)
  3. MiniBatchGD   — Mini-batch gradient descent (used with batch_size = k)
  4. MomentumGD    — Gradient descent with exponential-moving-average momentum:
                       v <- beta * v + (1 - beta) * g
                       theta <- theta - lr * v
  5. RMSProp       — Adaptive squared-gradient scaling:
                       s <- rho * s + (1 - rho) * g^2
                       theta <- theta - lr * g / (sqrt(s) + eps)
  6. Adam          — Adaptive Moment Estimation with bias correction (t starts at 1):
                       m <- beta1 * m + (1 - beta1) * g
                       v <- beta2 * v + (1 - beta2) * g^2
                       m_hat = m / (1 - beta1^t), v_hat = v / (1 - beta2^t)
                       theta <- theta - lr * m_hat / (sqrt(v_hat) + eps)
"""

from __future__ import annotations

from typing import Dict

import numpy as np

SUPPORTED_OPTIMIZERS = (
    "batch_gd",
    "sgd",
    "mini_batch_gd",
    "momentum",
    "rmsprop",
    "adam",
)


class BaseOptimizer:
    """Common interface for all scratch NumPy optimizers."""

    name: str = "base"

    def __init__(self, lr: float = 0.01) -> None:
        if lr <= 0.0:
            raise ValueError("Learning rate must be positive.")
        self.lr = float(lr)
        self.num_updates = 0

    def reset(self) -> None:
        self.num_updates = 0

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        raise NotImplementedError


class BatchGD(BaseOptimizer):
    """Full-batch Gradient Descent (pair with batch_size = N_train)."""

    name = "batch_gd"

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        for key in params:
            params[key] -= self.lr * grads[key]
        self.num_updates += 1


class SGD(BaseOptimizer):
    """Stochastic Gradient Descent (pair with batch_size = 1)."""

    name = "sgd"

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        for key in params:
            params[key] -= self.lr * grads[key]
        self.num_updates += 1


class MiniBatchGD(BaseOptimizer):
    """Mini-Batch Gradient Descent (pair with 1 < batch_size < N_train)."""

    name = "mini_batch_gd"

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        for key in params:
            params[key] -= self.lr * grads[key]
        self.num_updates += 1


class MomentumGD(BaseOptimizer):
    """Gradient Descent with Momentum (EMA velocity formulation)."""

    name = "momentum"

    def __init__(self, lr: float = 0.01, beta: float = 0.9) -> None:
        super().__init__(lr=lr)
        if not (0.0 <= beta < 1.0):
            raise ValueError("beta must be in [0, 1).")
        self.beta = float(beta)
        self.velocity: Dict[str, np.ndarray] = {}

    def reset(self) -> None:
        super().reset()
        self.velocity = {}

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        if not self.velocity:
            self.velocity = {k: np.zeros_like(v) for k, v in params.items()}
        for key in params:
            self.velocity[key] = self.beta * self.velocity[key] + (1.0 - self.beta) * grads[key]
            params[key] -= self.lr * self.velocity[key]
        self.num_updates += 1


class RMSProp(BaseOptimizer):
    """RMSProp adaptive learning-rate optimizer."""

    name = "rmsprop"

    def __init__(
        self, lr: float = 0.001, rho: float = 0.9, eps: float = 1e-8
    ) -> None:
        super().__init__(lr=lr)
        if not (0.0 <= rho < 1.0):
            raise ValueError("rho must be in [0, 1).")
        self.rho = float(rho)
        self.eps = float(eps)
        self.sq_avg: Dict[str, np.ndarray] = {}

    def reset(self) -> None:
        super().reset()
        self.sq_avg = {}

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        if not self.sq_avg:
            self.sq_avg = {k: np.zeros_like(v) for k, v in params.items()}
        for key in params:
            g = grads[key]
            self.sq_avg[key] = self.rho * self.sq_avg[key] + (1.0 - self.rho) * (g * g)
            params[key] -= self.lr * g / (np.sqrt(self.sq_avg[key]) + self.eps)
        self.num_updates += 1


class Adam(BaseOptimizer):
    """Adam optimizer with bias-corrected first and second moment estimates."""

    name = "adam"

    def __init__(
        self,
        lr: float = 0.001,
        beta1: float = 0.9,
        beta2: float = 0.999,
        eps: float = 1e-8,
    ) -> None:
        super().__init__(lr=lr)
        self.beta1 = float(beta1)
        self.beta2 = float(beta2)
        self.eps = float(eps)
        self.m: Dict[str, np.ndarray] = {}
        self.v: Dict[str, np.ndarray] = {}
        self.t = 0

    def reset(self) -> None:
        super().reset()
        self.m = {}
        self.v = {}
        self.t = 0

    def update(
        self, params: Dict[str, np.ndarray], grads: Dict[str, np.ndarray]
    ) -> None:
        if not self.m:
            self.m = {k: np.zeros_like(v) for k, v in params.items()}
            self.v = {k: np.zeros_like(v) for k, v in params.items()}
        self.t += 1
        bc1 = 1.0 - (self.beta1 ** self.t)
        bc2 = 1.0 - (self.beta2 ** self.t)
        for key in params:
            g = grads[key]
            self.m[key] = self.beta1 * self.m[key] + (1.0 - self.beta1) * g
            self.v[key] = self.beta2 * self.v[key] + (1.0 - self.beta2) * (g * g)
            m_hat = self.m[key] / bc1
            v_hat = self.v[key] / bc2
            params[key] -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
        self.num_updates += 1


def make_optimizer(name: str, lr: float = 0.001, **kwargs) -> BaseOptimizer:
    """Factory helper returning an optimizer instance by name."""
    key = name.lower()
    if key == "batch_gd":
        return BatchGD(lr=lr)
    if key == "sgd":
        return SGD(lr=lr)
    if key == "mini_batch_gd":
        return MiniBatchGD(lr=lr)
    if key == "momentum":
        return MomentumGD(lr=lr, beta=kwargs.get("beta", 0.9))
    if key == "rmsprop":
        return RMSProp(lr=lr, rho=kwargs.get("rho", 0.9), eps=kwargs.get("eps", 1e-8))
    if key == "adam":
        return Adam(
            lr=lr,
            beta1=kwargs.get("beta1", 0.9),
            beta2=kwargs.get("beta2", 0.999),
            eps=kwargs.get("eps", 1e-8),
        )
    raise ValueError(f"Unknown optimizer '{name}'. Choose from {SUPPORTED_OPTIMIZERS}.")
