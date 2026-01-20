"""Vectorized backtesting package for single and multi asset workflows."""
from __future__ import annotations

from typing import Optional

import pandas as pd

from vector_bt.sim.constraints import WeightConstraints
from vector_bt.sim.costs import CostModel, FixedBpsCost, FixedBpsOnTurnoverCost
from vector_bt.sim.engine import run_backtest, run_backtest_weights
from vector_bt.sim.results import BacktestResult
from vector_bt.utils.checks import normalize_inputs, validate_lag, validate_weights_inputs

__all__ = [
    "backtest_positions",
    "backtest_weights",
    "BacktestResult",
    "CostModel",
    "FixedBpsCost",
    "FixedBpsOnTurnoverCost",
    "WeightConstraints",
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
        Execution lag in bars. lag=0 is allowed but risky due to lookahead.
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
        Execution lag in bars. lag=0 is allowed but risky due to lookahead.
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
