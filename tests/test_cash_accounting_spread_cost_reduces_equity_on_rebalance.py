from __future__ import annotations

import pandas as pd

from vectorised_backtesting import ExecutionConfig, HalfSpreadBpsCost, backtest_weights_with_cash_accounting


def test_cash_accounting_spread_cost_reduces_equity_on_rebalance() -> None:
    index = pd.date_range("2021-01-01", periods=6, freq="D")
    prices = pd.DataFrame({"A": [100, 100, 100, 100, 100, 100]}, index=index)

    weights = pd.DataFrame({"A": [0.0, 1.0, 0.0, 1.0, 0.0, 1.0]}, index=index)

    no_costs = backtest_weights_with_cash_accounting(
        prices,
        weights,
        lag=0,
        execution=ExecutionConfig(initial_equity=1.0),
        trade_cost_model=None,
        financing=None,
    )

    with_spread = backtest_weights_with_cash_accounting(
        prices,
        weights,
        lag=0,
        execution=ExecutionConfig(initial_equity=1.0),
        trade_cost_model=HalfSpreadBpsCost(half_spread_bps=10.0),
        financing=None,
    )

    assert with_spread.net_equity.iloc[-1] < no_costs.net_equity.iloc[-1]
