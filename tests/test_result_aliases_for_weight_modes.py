from __future__ import annotations

import pandas as pd

from vectorised_backtesting import backtest_weights, backtest_weights_with_cash_accounting


def test_weight_backtest_aliases_are_shared() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100, 101, 102], "B": [50, 51, 52]}, index=index)
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [-0.5, -0.5, -0.5]}, index=index)

    result = backtest_weights(prices, weights, lag=0, cost_model=None)

    assert result.asset_returns is result.returns
    assert result.target_position is result.target_weights
    assert result.holdings is result.held_weights


def test_cash_accounting_aliases_are_shared() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100, 101, 102], "B": [50, 51, 52]}, index=index)
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [-0.5, -0.5, -0.5]}, index=index)

    result = backtest_weights_with_cash_accounting(prices, weights, lag=0)

    assert result.asset_returns is result.returns
    assert result.target_position is result.target_weights
    assert result.holdings is result.held_weights
