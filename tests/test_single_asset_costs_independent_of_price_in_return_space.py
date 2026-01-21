from __future__ import annotations

import pandas as pd

from vectorised_backtesting import FixedBpsCost, backtest_positions


def test_single_asset_costs_independent_of_price_in_return_space() -> None:
    index = pd.date_range("2021-01-01", periods=4, freq="D")
    prices_low = pd.Series([100, 100, 100, 100], index=index)
    prices_high = pd.Series([1000, 1000, 1000, 1000], index=index)
    target = pd.Series([0.0, 1.0, 1.0, 1.0], index=index)

    result_low = backtest_positions(prices_low, target, lag=0, cost_model=FixedBpsCost(10.0))
    result_high = backtest_positions(prices_high, target, lag=0, cost_model=FixedBpsCost(10.0))

    assert result_low.costs.iloc[2] == result_high.costs.iloc[2]
