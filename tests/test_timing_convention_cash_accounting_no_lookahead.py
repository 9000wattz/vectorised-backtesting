from __future__ import annotations

import pandas as pd

from vectorised_backtesting import ExecutionConfig, backtest_weights_with_cash_accounting


def test_cash_accounting_no_lookahead_with_lag_zero() -> None:
    index = pd.date_range("2021-01-01", periods=4, freq="D")
    prices = pd.DataFrame({"A": [100, 120, 120, 120]}, index=index)
    returns = prices.pct_change().fillna(0.0)
    target = (returns > 0).astype(float)

    result = backtest_weights_with_cash_accounting(
        prices,
        target,
        lag=0,
        execution=ExecutionConfig(initial_equity=1.0),
        trade_cost_model=None,
        financing=None,
    )

    assert result.net_returns.iloc[1] == 0.0
    assert result.net_returns.iloc[2] == 0.0
