"""Activation functions and their derivatives in pure NumPy (UCS551 Task 5)."""

from __future__ import annotations

import numpy as np

HIDDEN_ACTIVATIONS = ("sigmoid", "tanh", "relu", "leaky_relu")
OUTPUT_ACTIVATIONS = ("sigmoid", "softmax")


def sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def sigmoid_derivative(z: np.ndarray) -> np.ndarray:
    s = sigmoid(z)
    return s * (1.0 - s)


def tanh(z: np.ndarray) -> np.ndarray:
    return np.tanh(z)


def tanh_derivative(z: np.ndarray) -> np.ndarray:
    t = np.tanh(z)
    return 1.0 - t * t


def relu(z: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, z)


def relu_derivative(z: np.ndarray) -> np.ndarray:
    return (z > 0.0).astype(z.dtype)


def leaky_relu(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(z > 0.0, z, alpha * z)


def leaky_relu_derivative(z: np.ndarray, alpha: float = 0.01) -> np.ndarray:
    return np.where(z > 0.0, 1.0, alpha).astype(z.dtype)


def softmax(z: np.ndarray) -> np.ndarray:
    """Numerically stable row-wise softmax."""
    shifted = z - np.max(z, axis=1, keepdims=True)
    exp_z = np.exp(shifted)
    return exp_z / np.sum(exp_z, axis=1, keepdims=True)


def apply_hidden_activation(
    z: np.ndarray, name: str, leaky_alpha: float = 0.01
) -> np.ndarray:
    key = name.lower()
    if key == "sigmoid":
        return sigmoid(z)
    if key == "tanh":
        return tanh(z)
    if key == "relu":
        return relu(z)
    if key == "leaky_relu":
        return leaky_relu(z, alpha=leaky_alpha)
    raise ValueError(f"Unsupported hidden activation '{name}'. Choose from {HIDDEN_ACTIVATIONS}.")


def apply_hidden_derivative(
    z: np.ndarray, name: str, leaky_alpha: float = 0.01
) -> np.ndarray:
    key = name.lower()
    if key == "sigmoid":
        return sigmoid_derivative(z)
    if key == "tanh":
        return tanh_derivative(z)
    if key == "relu":
        return relu_derivative(z)
    if key == "leaky_relu":
        return leaky_relu_derivative(z, alpha=leaky_alpha)
    raise ValueError(f"Unsupported hidden activation '{name}'. Choose from {HIDDEN_ACTIVATIONS}.")


def apply_output_activation(z: np.ndarray, name: str) -> np.ndarray:
    key = name.lower()
    if key == "softmax":
        return softmax(z)
    if key == "sigmoid":
        return sigmoid(z)
    raise ValueError(f"Unsupported output activation '{name}'. Choose from {OUTPUT_ACTIVATIONS}.")
