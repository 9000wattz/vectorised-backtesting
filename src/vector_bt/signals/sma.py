from __future__ import annotations

import numpy as np
import pandas as pd

from vector_bt.signals.utils import simple_moving_average


def sma_crossover(
    prices: pd.Series | pd.DataFrame,
    fast: int,
    slow: int,
    long_only: bool = False,
) -> pd.Series:
    """Generate SMA crossover target positions."""
    if fast <= 0 or slow <= 0:
        raise ValueError("fast and slow windows must be > 0")

    if isinstance(prices, pd.DataFrame):
        if prices.shape[1] != 1:
            raise ValueError("prices must have exactly one column for single-asset mode")
        series = prices.iloc[:, 0]
    else:
        series = prices

    fast_sma = simple_moving_average(series, fast)
    slow_sma = simple_moving_average(series, slow)

    if long_only:
        signal = np.where(fast_sma > slow_sma, 1.0, 0.0)
    else:
        signal = np.where(fast_sma > slow_sma, 1.0, -1.0)

    return pd.Series(signal, index=series.index, name="target_position")
