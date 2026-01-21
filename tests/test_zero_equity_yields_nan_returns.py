from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import ExecutionConfig, backtest_weights_with_cash_accounting


def test_zero_equity_yields_nan_returns() -> None:
    index = pd.date_range("2021-01-01", periods=3, freq="D")
    prices = pd.DataFrame({"A": [100, 100, 100]}, index=index)
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=index)

    result = backtest_weights_with_cash_accounting(
        prices,
        weights,
        lag=0,
        execution=ExecutionConfig(initial_equity=0.0),
        trade_cost_model=None,
        financing=None,
    )

    assert np.isnan(result.net_returns.iloc[1])
    assert np.isnan(result.turnover.iloc[1])
