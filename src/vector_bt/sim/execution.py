from __future__ import annotations

import numpy as np


def apply_execution_lag(target_position: np.ndarray, lag: int) -> np.ndarray:
    """Shift target positions by lag, leaving leading values as NaN."""
    if target_position.ndim != 2:
        raise ValueError("target_position must be a 2D array")
    if lag < 0:
        raise ValueError("lag must be >= 0")

    if lag == 0:
        return target_position.astype(float, copy=True)

    holdings = np.full_like(target_position, np.nan, dtype=float)
    holdings[lag:] = target_position[:-lag]
    return holdings


def compute_trades(holdings: np.ndarray) -> np.ndarray:
    """Compute trades from changes in holdings, treating NaNs as zero."""
    if holdings.ndim != 2:
        raise ValueError("holdings must be a 2D array")

    safe_holdings = np.nan_to_num(holdings, nan=0.0)
    trades = np.zeros_like(safe_holdings, dtype=float)
    trades[0] = safe_holdings[0]
    trades[1:] = safe_holdings[1:] - safe_holdings[:-1]
    return trades
