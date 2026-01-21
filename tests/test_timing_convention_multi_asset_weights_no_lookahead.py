from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import backtest_weights


def test_multi_asset_weights_no_lookahead_with_lag_zero() -> None:
    index = pd.date_range("2021-01-01", periods=4, freq="D")
    prices = pd.DataFrame(
        {"A": [100, 120, 120, 120], "B": [100, 100, 100, 100]}, index=index
    )
    returns = prices.pct_change().fillna(0.0)

    target = (returns > 0).astype(float)
    result = backtest_weights(prices, target, lag=0, cost_model=None)

    assert result.gross_returns.iloc[1] == 0.0
    assert result.gross_returns.iloc[2] == 0.0
