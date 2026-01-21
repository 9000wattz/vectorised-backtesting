from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import ExecutionConfig, backtest_weights_with_cash_accounting


def test_cash_accounting_conservation_no_costs_constant_prices() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.DataFrame({"A": [100] * 5, "B": [50] * 5}, index=index)
    weights = pd.DataFrame({"A": [0.5] * 5, "B": [-0.5] * 5}, index=index)

    result = backtest_weights_with_cash_accounting(
        prices,
        weights,
        lag=1,
        execution=ExecutionConfig(initial_equity=1.0),
        trade_cost_model=None,
        financing=None,
    )

    assert np.allclose(result.net_equity.values, 1.0)
