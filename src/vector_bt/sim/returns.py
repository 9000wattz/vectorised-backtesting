from __future__ import annotations

import numpy as np


def compute_simple_returns(prices: np.ndarray) -> np.ndarray:
    """Compute simple percentage returns with a zero first bar.

    Accepted shapes are (t,), (t, 1), and (t, n). Output shape matches input.
    """
    if prices.ndim == 1:
        prices = prices.reshape(-1, 1)
        squeeze_output = True
    elif prices.ndim == 2:
        squeeze_output = False
    else:
        raise ValueError("prices must be a 1D or 2D array")

    if np.any(prices <= 0):
        raise ValueError("prices must be positive")

    returns = np.zeros_like(prices, dtype=float)
    returns[1:] = prices[1:] / prices[:-1] - 1.0

    if squeeze_output:
        return returns[:, 0]
    return returns
