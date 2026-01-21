from __future__ import annotations

import pandas as pd
import pytest

from vectorised_backtesting import (
    ExecutionConfig,
    backtest_positions,
    backtest_weights,
    backtest_weights_with_cash_accounting,
)


def test_nonpositive_prices_raise_error() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.Series([100, 0, 101], index=index)
    target = pd.Series([0.0, 1.0, 1.0], index=index)

    with pytest.raises(ValueError, match="prices must be positive"):
        backtest_positions(prices, target, lag=0)


def test_nonpositive_multi_asset_prices_raise_error() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100, -1, 101], "B": [50, 51, 52]}, index=index)
    weights = pd.DataFrame({"A": [0.5, 0.5, 0.5], "B": [-0.5, -0.5, -0.5]}, index=index)

    with pytest.raises(ValueError, match="prices must be positive"):
        backtest_weights(prices, weights, lag=0)


def test_nonpositive_execution_prices_raise_error() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100, 101, 102]}, index=index)
    execution_prices = pd.DataFrame({"A": [100, 0, 102]}, index=index)
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=index)

    execution = ExecutionConfig(execution_prices=execution_prices)

    with pytest.raises(ValueError, match="execution_prices must be positive"):
        backtest_weights_with_cash_accounting(prices, weights, lag=0, execution=execution)
