from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import estimate_cov, estimate_mu
from vectorised_backtesting.optim.estimators import returns_from_prices


def test_estimators_shapes_and_alignment() -> None:
    index = pd.date_range("2020-01-01", periods=10, freq="D")
    prices = pd.DataFrame(
        {"A": np.linspace(100, 110, 10), "B": np.linspace(50, 55, 10)}, index=index
    )
    returns = returns_from_prices(prices)
    mu = estimate_mu(returns)
    cov = estimate_cov(returns)

    assert list(mu.index) == list(prices.columns)
    assert list(cov.index) == list(prices.columns)
    assert list(cov.columns) == list(prices.columns)

    mu_ew = estimate_mu(returns, ew_span=3)
    cov_ew = estimate_cov(returns, ew_span=3)

    assert np.isfinite(mu_ew.values).all()
    assert np.isfinite(cov_ew.values).all()
