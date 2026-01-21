from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import FixedBpsCost, backtest_positions


def test_equity_compounds_from_net_returns() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.Series([100, 102, 104, 106, 108], index=index)
    target = pd.Series([0.0, 1.0, 1.0, 1.0, 1.0], index=index)

    result = backtest_positions(prices, target, lag=0, cost_model=FixedBpsCost(10.0))

    expected = np.cumprod(1.0 + result.net_returns.values)
    assert np.allclose(result.net_equity.values, expected)
