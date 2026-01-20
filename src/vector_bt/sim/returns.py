from __future__ import annotations

import numpy as np


def compute_simple_returns(prices: np.ndarray) -> np.ndarray:
    """Compute simple percentage returns with a zero first bar.

    prices is expected to be a 2D array of shape (t, 1).
    """
    if prices.ndim != 2:
        raise ValueError("prices must be a 2D array")
    returns = np.zeros_like(prices, dtype=float)
    returns[1:] = prices[1:] / prices[:-1] - 1.0
    return returns
