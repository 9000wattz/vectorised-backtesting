from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import FixedBpsCost, backtest_positions


def test_single_asset_no_lookahead_with_lag_zero() -> None:
    index = pd.date_range("2021-01-01", periods=4, freq="D")
    prices = pd.Series([100, 120, 120, 120], index=index)
    returns = prices.pct_change().fillna(0.0)

    target = pd.Series((returns > 0).astype(float), index=index)
    result = backtest_positions(prices, target, lag=0, cost_model=None)

    assert result.gross_returns.iloc[1] == 0.0
    assert result.gross_returns.iloc[2] == 0.0


def test_single_asset_cost_applied_on_trade_bar() -> None:
    index = pd.date_range("2021-01-01", periods=4, freq="D")
    prices = pd.Series([100, 110, 110, 110], index=index)
    target = pd.Series([0.0, 1.0, 1.0, 1.0], index=index)

    result = backtest_positions(prices, target, lag=0, cost_model=FixedBpsCost(10.0))

    assert result.costs.iloc[1] == 0.0
    assert result.costs.iloc[2] > 0.0
    assert result.costs.iloc[3] == 0.0
