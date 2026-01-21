from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import ExecutionConfig, backtest_weights, backtest_weights_with_cash_accounting


def test_cash_accounting_matches_weight_returns_when_no_costs() -> None:
    rng = np.random.default_rng(123)
    periods = 200
    assets = ["A", "B", "C"]
    raw_returns = rng.normal(0.0, 0.001, size=(periods, len(assets)))
    raw_returns[0, :] = 0.0
    index = pd.date_range("2020-01-01", periods=periods, freq="D")
    prices = pd.DataFrame(
        100 * np.cumprod(1 + raw_returns, axis=0), index=index, columns=assets
    )

    weights = pd.DataFrame({"A": 0.4, "B": 0.4, "C": 0.2}, index=index).astype(float)

    result_weights = backtest_weights(prices, weights, lag=0, cost_model=None)
    result_cash = backtest_weights_with_cash_accounting(
        prices,
        weights,
        lag=0,
        execution=ExecutionConfig(initial_equity=1.0, allow_fractional_shares=True),
        trade_cost_model=None,
        financing=None,
    )

    assert np.allclose(
        result_cash.net_returns.values, result_weights.net_returns.values, atol=1e-10
    )
