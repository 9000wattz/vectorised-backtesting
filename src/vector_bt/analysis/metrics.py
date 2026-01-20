from __future__ import annotations

import numpy as np
import pandas as pd


def total_return(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    return equity.iloc[-1] / equity.iloc[0] - 1.0


def cagr(equity: pd.Series, periods_per_year: int = 252) -> float:
    if equity.empty:
        return float("nan")
    n_periods = len(equity)
    if n_periods <= 1:
        return float("nan")
    years = n_periods / periods_per_year
    if years <= 0:
        return float("nan")
    start = equity.iloc[0]
    if start <= 0:
        return float("nan")
    return (equity.iloc[-1] / start) ** (1.0 / years) - 1.0


def annualised_vol(returns: pd.Series, periods_per_year: int = 252) -> float:
    if returns.empty:
        return float("nan")
    return returns.std(ddof=0) * np.sqrt(periods_per_year)


def sharpe(
    returns: pd.Series, periods_per_year: int = 252, risk_free: float = 0.0
) -> float:
    if returns.empty:
        return float("nan")
    excess = returns - (risk_free / periods_per_year)
    vol = excess.std(ddof=0)
    if vol == 0:
        return float("nan")
    return excess.mean() / vol * np.sqrt(periods_per_year)


def max_drawdown(equity: pd.Series) -> float:
    if equity.empty:
        return float("nan")
    running_max = equity.cummax()
    drawdown = equity / running_max - 1.0
    return drawdown.min()


def turnover_mean(turnover: pd.Series) -> float:
    if turnover.empty:
        return float("nan")
    return turnover.abs().mean()
