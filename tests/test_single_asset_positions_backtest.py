from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import FixedBpsCost, backtest_positions


def test_single_asset_no_lookahead_with_lag() -> None:
    rng = np.random.default_rng(42)
    periods = 2000
    raw_returns = rng.normal(0.0, 0.01, size=periods)
    raw_returns[0] = 0.0

    index = pd.date_range("2020-01-01", periods=periods, freq="D")
    prices = pd.Series(100 * np.cumprod(1 + raw_returns), index=index)
    target = pd.Series(np.sign(raw_returns), index=index)

    result_no_lag = backtest_positions(prices, target, lag=0)
    result_lag = backtest_positions(prices, target, lag=1)

    assert abs(result_no_lag.gross_returns.iloc[2:].mean()) < 0.001
    assert abs(result_lag.gross_returns.iloc[2:].mean()) < 0.001


def test_single_asset_zero_cost_identity() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.Series([100, 101, 102, 103, 104], index=index)
    target = pd.Series([0, 1, 1, 0, 0], index=index)

    result = backtest_positions(prices, target, lag=1, cost_model=None)

    assert np.allclose(result.net_returns.values, result.gross_returns.values)


def test_single_asset_zero_trades_zero_costs() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.Series([100, 101, 102, 103, 104], index=index)
    target = pd.Series([0, 0, 0, 0, 0], index=index)

    result = backtest_positions(prices, target, lag=1, cost_model=FixedBpsCost(10.0))

    assert (result.trades == 0).all()
    assert (result.costs == 0).all()


def test_single_asset_alignment_error() -> None:
    prices = pd.Series([100, 101, 102], index=pd.date_range("2021-01-01", periods=3))
    target = pd.Series([0, 1, 0], index=pd.date_range("2021-01-02", periods=3))

    try:
        backtest_positions(prices, target, lag=1)
    except ValueError as exc:
        assert "indices must align" in str(exc)
    else:
        raise AssertionError("Expected ValueError for misaligned indices")
