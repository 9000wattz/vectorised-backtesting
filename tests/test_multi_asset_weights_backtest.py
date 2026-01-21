from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import FixedBpsOnTurnoverCost, WeightConstraints, backtest_weights


def test_multi_asset_columns_mismatch_raises() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100, 101, 102]}, index=index)
    weights = pd.DataFrame({"B": [0.0, 0.0, 0.0]}, index=index)

    try:
        backtest_weights(prices, weights, lag=1)
    except ValueError as exc:
        assert "columns must align" in str(exc)
    else:
        raise AssertionError("Expected ValueError for column mismatch")


def test_multi_asset_zero_cost_identity() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.DataFrame(
        {"A": [100, 101, 102, 103, 104], "B": [50, 49, 50, 51, 52]}, index=index
    )
    weights = pd.DataFrame({"A": [0.5] * 5, "B": [-0.5] * 5}, index=index)

    result = backtest_weights(prices, weights, lag=1, cost_model=None)

    assert np.allclose(result.net_returns.values, result.gross_returns.values)


def test_multi_asset_zero_trades_zero_costs() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.DataFrame(
        {"A": [100, 101, 102, 103, 104], "B": [50, 49, 50, 51, 52]}, index=index
    )
    weights = pd.DataFrame({"A": [0.0] * 5, "B": [0.0] * 5}, index=index)

    result = backtest_weights(
        prices, weights, lag=1, cost_model=FixedBpsOnTurnoverCost(10.0)
    )

    assert (result.trades == 0).all().all()
    assert (result.costs == 0).all()


def test_multi_asset_lag_prevents_lookahead() -> None:
    rng = np.random.default_rng(123)
    periods = 1500
    assets = ["A", "B", "C"]
    raw_returns = rng.normal(0.0, 0.01, size=(periods, len(assets)))
    raw_returns[0, :] = 0.0
    index = pd.date_range("2020-01-01", periods=periods, freq="D")
    prices = pd.DataFrame(
        100 * np.cumprod(1 + raw_returns, axis=0), index=index, columns=assets
    )

    signs = np.sign(raw_returns)
    gross = np.abs(signs).sum(axis=1, keepdims=True)
    gross[gross == 0] = 1.0
    weights = signs / gross
    weights_df = pd.DataFrame(weights, index=index, columns=assets)

    result_no_lag = backtest_weights(prices, weights_df, lag=0)
    result_lag = backtest_weights(prices, weights_df, lag=1)

    assert abs(result_no_lag.gross_returns.iloc[2:].mean()) < 0.0005
    assert abs(result_lag.gross_returns.iloc[2:].mean()) < 0.0005


def test_multi_asset_weight_constraints_apply() -> None:
    index = pd.date_range("2021-01-01", periods=2, freq="D")
    weights = pd.DataFrame(
        {"A": [2.0, -2.0], "B": [1.0, -1.0]}, index=index
    )
    constraints = WeightConstraints(max_abs_weight=1.0, net_target=0.0, gross_limit=1.5)
    constrained = constraints.apply(weights)

    assert (constrained.abs() <= 1.0 + 1e-12).all().all()
    assert np.allclose(constrained.sum(axis=1).values, 0.0)
    assert (constrained.abs().sum(axis=1) <= 1.5 + 1e-12).all()
