from __future__ import annotations

import pandas as pd

from vectorised_backtesting import backtest_weights_with_cash_accounting


def test_cash_accounting_alignment_errors_are_raised() -> None:
    prices = pd.DataFrame(
        {"A": [100, 101, 102]}, index=pd.date_range("2021-01-01", periods=3)
    )
    weights = pd.DataFrame(
        {"B": [0.0, 0.0, 0.0]}, index=pd.date_range("2021-01-01", periods=3)
    )

    try:
        backtest_weights_with_cash_accounting(prices, weights, lag=1)
    except ValueError as exc:
        assert "columns must align" in str(exc)
    else:
        raise AssertionError("Expected ValueError for column mismatch")
