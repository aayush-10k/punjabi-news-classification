"""Weight and bias initializers implemented in pure NumPy (UCS551 Task 5)."""

from __future__ import annotations

from typing import Dict, List

import numpy as np

SUPPORTED_INITS = ("random", "xavier", "he")


def initialize_parameters(
    layer_dims: List[int],
    method: str = "he",
    seed: int = 42,
    random_scale: float = 0.01,
    dtype=np.float64,
) -> Dict[str, np.ndarray]:
    """Initialize weight matrices W1..WL and bias vectors b1..bL.

    Args:
        layer_dims: [input_dim, h1, h2, ..., output_dim].
        method: 'random', 'xavier' (Glorot normal), or 'he' (Kaiming normal).
        seed: Random seed for reproducible initialization.
        random_scale: Std dev used when method == 'random'.
        dtype: NumPy float dtype (use float64 for gradient checking).
    """
    if len(layer_dims) < 2:
        raise ValueError("layer_dims must contain at least input and output sizes.")
    method_key = method.lower()
    if method_key not in SUPPORTED_INITS:
        raise ValueError(f"Unsupported initializer '{method}'. Choose from {SUPPORTED_INITS}.")

    rng = np.random.default_rng(seed)
    params: Dict[str, np.ndarray] = {}
    for l in range(1, len(layer_dims)):
        fan_in, fan_out = layer_dims[l - 1], layer_dims[l]
        if method_key == "random":
            std = random_scale
        elif method_key == "xavier":
            std = np.sqrt(2.0 / (fan_in + fan_out))
        else:  # he
            std = np.sqrt(2.0 / fan_in)
        params[f"W{l}"] = (rng.standard_normal((fan_in, fan_out)) * std).astype(dtype)
        params[f"b{l}"] = np.zeros((1, fan_out), dtype=dtype)
    return params
