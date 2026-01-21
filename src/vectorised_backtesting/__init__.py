"""Vectorized backtesting package for single and multi asset workflows."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from vectorised_backtesting.optim import (
    OptimisationConstraints,
    estimate_cov,
    estimate_mu,
    mean_variance_weights,
    minimum_variance_weights,
    returns_from_prices,
    solve_mean_variance,
)
from vectorised_backtesting.sim.constraints import WeightConstraints
from vectorised_backtesting.sim.costs import (
    CommissionPerShareCost,
    CompositeTradeCostModel,
    CostModel,
    FixedBpsCost,
    FixedBpsOnTurnoverCost,
    HalfSpreadBpsCost,
    TradeCostModel,
)
from vectorised_backtesting.sim.engine import (
    run_backtest,
    run_backtest_weights,
    run_backtest_weights_with_cash_accounting,
)
from vectorised_backtesting.sim.execution import ExecutionConfig, FinancingConfig
from vectorised_backtesting.sim.results import BacktestResult
from vectorised_backtesting.utils.checks import normalize_inputs, validate_lag, validate_weights_inputs

__all__ = [
    "backtest_positions",
    "backtest_weights",
    "backtest_weights_with_cash_accounting",
    "BacktestResult",
    "CostModel",
    "TradeCostModel",
    "FixedBpsCost",
    "FixedBpsOnTurnoverCost",
    "CommissionPerShareCost",
    "HalfSpreadBpsCost",
    "CompositeTradeCostModel",
    "WeightConstraints",
    "ExecutionConfig",
    "FinancingConfig",
    "solve_mean_variance",
    "OptimisationConstraints",
    "estimate_cov",
    "estimate_mu",
    "returns_from_prices",
    "mean_variance_weights",
    "minimum_variance_weights",
]


def backtest_positions(
    prices: pd.Series | pd.DataFrame,
    target_position: pd.Series | pd.DataFrame,
    lag: int = 1,
    cost_model: Optional[CostModel] = None,
) -> BacktestResult:
    """Run a single-asset vectorized backtest.

    Parameters
    ----------
    prices:
        Series or DataFrame of prices. Must align on index with target_position.
    target_position:
        Series or DataFrame of target positions. Must align on index with prices.
    lag:
        Execution lag in bars. lag=0 uses the previous bar target under the global timeline.
    cost_model:
        Optional cost model applied on trades.
    """

    validate_lag(lag)
    prices_df, target_df = normalize_inputs(prices, target_position)

    return run_backtest(
        prices_df=prices_df,
        target_position_df=target_df,
        lag=lag,
        cost_model=cost_model,
    )


def backtest_weights(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    lag: int = 1,
    cost_model: Optional[CostModel] = None,
    constraints: Optional[WeightConstraints] = None,
) -> BacktestResult:
    """Run a multi asset weight-based vectorized backtest.

    Parameters
    ----------
    prices:
        DataFrame of prices. Must align on index and columns with target_weights.
    target_weights:
        DataFrame of target weights. Must align on index and columns with prices.
    lag:
        Execution lag in bars. lag=0 uses the previous bar target under the global timeline.
    cost_model:
        Optional cost model applied on trades.
    constraints:
        Optional weight constraints applied to target weights.
    """

    validate_lag(lag)
    prices_df, weights_df = validate_weights_inputs(prices, target_weights)

    return run_backtest_weights(
        prices_df=prices_df,
        target_weights_df=weights_df,
        lag=lag,
        cost_model=cost_model,
        constraints=constraints,
    )


def backtest_weights_with_cash_accounting(
    prices: pd.DataFrame,
    target_weights: pd.DataFrame,
    lag: int = 1,
    constraints: Optional[WeightConstraints] = None,
    execution: Optional[ExecutionConfig] = None,
    trade_cost_model: Optional[TradeCostModel] = None,
    financing: Optional[FinancingConfig] = None,
) -> BacktestResult:
    """Run a multi asset backtest with trade and cash accounting.

    Parameters
    ----------
    prices:
        DataFrame of mark prices. Must align on index and columns with target_weights.
    target_weights:
        DataFrame of target weights. Must align on index and columns with prices.
    lag:
        Execution lag in bars. lag=0 uses the previous bar target under the global timeline.
    constraints:
        Optional weight constraints applied to target weights.
    execution:
        Execution settings such as initial equity and execution prices.
    trade_cost_model:
        Trade cost model applied in cash terms at trade time.
    financing:
        Financing configuration for cash and borrow accruals.
    """

    validate_lag(lag)
    prices_df, weights_df = validate_weights_inputs(prices, target_weights)

    return run_backtest_weights_with_cash_accounting(
        prices_df=prices_df,
        target_weights_df=weights_df,
        lag=lag,
        constraints=constraints,
        execution=execution,
        trade_cost_model=trade_cost_model,
        financing=financing,
    )
