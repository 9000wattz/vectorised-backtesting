from __future__ import annotations

import numpy as np
import pandas as pd


def returns_from_prices(prices: pd.DataFrame, method: str = "simple") -> pd.DataFrame:
    """Compute simple returns from prices."""
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if method != "simple":
        raise ValueError("method must be 'simple'")
    returns = prices.pct_change()
    return returns.dropna(how="all")


def estimate_mu(
    returns: pd.DataFrame,
    method: str = "mean",
    ew_span: int | None = None,
) -> pd.Series:
    """Estimate expected returns from a returns DataFrame."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    if method != "mean":
        raise ValueError("method must be 'mean'")
    if ew_span is not None and ew_span <= 0:
        raise ValueError("ew_span must be positive")

    if ew_span is None:
        mu = returns.mean()
    else:
        mu = returns.ewm(span=ew_span, adjust=False).mean().iloc[-1]

    return mu


def _ewm_cov(returns: pd.DataFrame, span: int) -> pd.DataFrame:
    cov = returns.ewm(span=span, adjust=False).cov()
    last_idx = returns.index[-1]
    cov_at_end = cov.loc[last_idx]
    cov_at_end.index.name = None
    cov_at_end.columns.name = None
    return cov_at_end


def estimate_cov(
    returns: pd.DataFrame,
    method: str = "sample",
    ew_span: int | None = None,
) -> pd.DataFrame:
    """Estimate covariance matrix from returns."""
    if not isinstance(returns, pd.DataFrame):
        raise TypeError("returns must be a pandas DataFrame")
    if method != "sample":
        raise ValueError("method must be 'sample'")
    if ew_span is not None and ew_span <= 0:
        raise ValueError("ew_span must be positive")

    if ew_span is None:
        cov = returns.cov()
    else:
        cov = _ewm_cov(returns, ew_span)

    return cov
