from __future__ import annotations

from typing import Optional

import numpy as np
import pandas as pd

from vectorised_backtesting.sim.constraints import WeightConstraints
from vectorised_backtesting.sim.costs import CostModel, TradeCostModel
from vectorised_backtesting.sim.execution import ExecutionConfig, FinancingConfig, apply_execution_lag, compute_trades
from vectorised_backtesting.sim.returns import compute_simple_returns
from vectorised_backtesting.sim.results import BacktestResult
from vectorised_backtesting.utils.checks import to_2d_array, to_2d_matrix, validate_weights_inputs


def _series_from_array(array: np.ndarray, index: pd.Index, name: str) -> pd.Series:
    if array.ndim != 2 or array.shape[1] != 1:
        raise ValueError("array must be a 2D single-column array")
    return pd.Series(array[:, 0], index=index, name=name)


def _dataframe_from_array(
    array: np.ndarray, index: pd.Index, columns: pd.Index, name: str
) -> pd.DataFrame:
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return pd.DataFrame(array, index=index, columns=columns)


def _build_cost_config(cost_model: Optional[CostModel]) -> dict:
    if cost_model is None:
        return {"model": None}
    if hasattr(cost_model, "metadata"):
        return {"model": cost_model.metadata()}
    return {"model": {"name": cost_model.__class__.__name__}}


def _build_trade_cost_config(trade_cost_model: Optional[TradeCostModel]) -> dict:
    if trade_cost_model is None:
        return {"model": None}
    if hasattr(trade_cost_model, "metadata"):
        return {"model": trade_cost_model.metadata()}
    return {"model": {"name": trade_cost_model.__class__.__name__}}


def _coerce_costs_2d(costs: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if costs.ndim == 1:
        costs = costs.reshape(-1, 1)
    if costs.shape != target_shape:
        raise ValueError("costs shape does not match expected 2D shape")
    return costs


def _coerce_costs_1d(costs: np.ndarray, expected_len: int) -> np.ndarray:
    if costs.ndim == 2:
        if costs.shape[1] == 1:
            costs = costs[:, 0]
        else:
            costs = costs.sum(axis=1)
    if costs.ndim != 1 or costs.shape[0] != expected_len:
        raise ValueError("costs shape does not match expected 1D length")
    return costs


def _coerce_trade_costs_2d(costs: np.ndarray, target_shape: tuple[int, int]) -> np.ndarray:
    if costs.ndim == 1:
        if costs.shape[0] != target_shape[1]:
            raise ValueError("trade costs shape does not match expected assets length")
        costs = costs.reshape(1, -1)
    if costs.shape != target_shape:
        raise ValueError("trade costs shape does not match expected 2D shape")
    return costs


def _resolve_rate(rate: float | pd.Series, index: pd.Index, name: str) -> np.ndarray:
    if isinstance(rate, pd.Series):
        if not rate.index.equals(index):
            raise ValueError(f"{name} index must align with prices")
        return rate.to_numpy(dtype=float)
    return np.full(len(index), float(rate), dtype=float)


def _validate_execution_prices(
    prices_df: pd.DataFrame, execution_prices: pd.DataFrame
) -> pd.DataFrame:
    if not isinstance(execution_prices, pd.DataFrame):
        raise TypeError("execution_prices must be a pandas DataFrame")
    if not prices_df.index.equals(execution_prices.index):
        raise ValueError("prices and execution_prices indices must align")
    if not prices_df.columns.equals(execution_prices.columns):
        raise ValueError("prices and execution_prices columns must align")
    return execution_prices


def _validate_positive_prices(prices: np.ndarray, name: str) -> None:
    if np.any(prices <= 0):
        raise ValueError(f"{name} must be positive")


def run_backtest(
    prices_df: pd.DataFrame,
    target_position_df: pd.DataFrame,
    lag: int,
    cost_model: Optional[CostModel],
) -> BacktestResult:
    index = prices_df.index
    prices = to_2d_array(prices_df, "prices")
    target_position = to_2d_array(target_position_df, "target_position")

    returns = compute_simple_returns(prices)
    execution_prices = prices.copy()
    execution_prices[1:] = prices[:-1]
    holdings = apply_execution_lag(target_position, lag + 1)

    safe_holdings = np.nan_to_num(holdings, nan=0.0)
    trades = compute_trades(holdings)

    gross_returns = safe_holdings * returns
    gross_equity = np.cumprod(1.0 + gross_returns, axis=0)

    turnover = np.abs(trades)
    turnover_notional = turnover * execution_prices

    if cost_model is None:
        costs = np.zeros_like(gross_returns)
    else:
        meta = {
            "turnover": turnover,
            "turnover_notional": turnover_notional,
            "equity": gross_equity,
        }
        costs = cost_model.compute(trades=trades, prices=execution_prices, meta=meta)
        costs = _coerce_costs_2d(costs, gross_returns.shape)

    net_returns = gross_returns - costs
    net_equity = np.cumprod(1.0 + net_returns, axis=0)

    return BacktestResult(
        index=index,
        prices=_series_from_array(prices, index, "prices"),
        returns=_series_from_array(returns, index, "returns"),
        asset_returns=None,
        target_position=_series_from_array(target_position, index, "target_position"),
        target_weights=None,
        holdings=_series_from_array(holdings, index, "holdings"),
        held_weights=None,
        trades=_series_from_array(trades, index, "trades"),
        gross_returns=_series_from_array(gross_returns, index, "gross_returns"),
        costs=_series_from_array(costs, index, "costs"),
        net_returns=_series_from_array(net_returns, index, "net_returns"),
        gross_equity=_series_from_array(gross_equity, index, "gross_equity"),
        net_equity=_series_from_array(net_equity, index, "net_equity"),
        turnover=_series_from_array(turnover, index, "turnover"),
        config={"lag": lag, "costs": _build_cost_config(cost_model)},
    )


def run_backtest_weights(
    prices_df: pd.DataFrame,
    target_weights_df: pd.DataFrame,
    lag: int,
    cost_model: Optional[CostModel],
    constraints: Optional[WeightConstraints],
) -> BacktestResult:
    prices_df, target_weights_df = validate_weights_inputs(prices_df, target_weights_df)
    index = prices_df.index
    columns = prices_df.columns

    if constraints is not None:
        target_weights_df = constraints.apply(target_weights_df)

    prices = to_2d_matrix(prices_df, "prices")
    target_weights = to_2d_matrix(target_weights_df, "target_weights")

    asset_returns = compute_simple_returns(prices)
    execution_prices = prices.copy()
    execution_prices[1:] = prices[:-1]
    held_weights = apply_execution_lag(target_weights, lag + 1)

    safe_held = np.nan_to_num(held_weights, nan=0.0)
    trades = compute_trades(held_weights)

    gross_returns = (safe_held * asset_returns).sum(axis=1)
    gross_equity = np.cumprod(1.0 + gross_returns)

    turnover = np.abs(trades).sum(axis=1)

    if cost_model is None:
        costs = np.zeros_like(gross_returns)
    else:
        meta = {
            "turnover": np.abs(trades),
            "turnover_sum": turnover,
            "equity": gross_equity,
        }
        costs = cost_model.compute(trades=trades, prices=execution_prices, meta=meta)
        costs = _coerce_costs_1d(costs, expected_len=len(index))

    net_returns = gross_returns - costs
    net_equity = np.cumprod(1.0 + net_returns)

    prices_out = _dataframe_from_array(prices, index, columns, "prices")
    asset_returns_out = _dataframe_from_array(
        asset_returns, index, columns, "asset_returns"
    )
    target_weights_out = _dataframe_from_array(
        target_weights, index, columns, "target_weights"
    )
    held_weights_out = _dataframe_from_array(
        held_weights, index, columns, "held_weights"
    )
    trades_out = _dataframe_from_array(trades, index, columns, "trades")

    return BacktestResult(
        index=index,
        prices=prices_out,
        returns=asset_returns_out,
        asset_returns=asset_returns_out,
        target_position=target_weights_out,
        target_weights=target_weights_out,
        holdings=held_weights_out,
        held_weights=held_weights_out,
        trades=trades_out,
        gross_returns=pd.Series(gross_returns, index=index, name="gross_returns"),
        costs=pd.Series(costs, index=index, name="costs"),
        net_returns=pd.Series(net_returns, index=index, name="net_returns"),
        gross_equity=pd.Series(gross_equity, index=index, name="gross_equity"),
        net_equity=pd.Series(net_equity, index=index, name="net_equity"),
        turnover=pd.Series(turnover, index=index, name="turnover"),
        config={
            "lag": lag,
            "costs": _build_cost_config(cost_model),
            "constraints": None if constraints is None else constraints.__dict__,
        },
    )


def run_backtest_weights_with_cash_accounting(
    prices_df: pd.DataFrame,
    target_weights_df: pd.DataFrame,
    lag: int,
    constraints: Optional[WeightConstraints],
    execution: Optional[ExecutionConfig],
    trade_cost_model: Optional[TradeCostModel],
    financing: Optional[FinancingConfig],
) -> BacktestResult:
    prices_df, target_weights_df = validate_weights_inputs(prices_df, target_weights_df)
    index = prices_df.index
    columns = prices_df.columns

    if constraints is not None:
        target_weights_df = constraints.apply(target_weights_df)

    execution = execution or ExecutionConfig()
    financing = financing or FinancingConfig()

    execution_prices_df = (
        prices_df
        if execution.execution_prices is None
        else _validate_execution_prices(prices_df, execution.execution_prices)
    )

    prices = to_2d_matrix(prices_df, "prices")
    execution_prices = to_2d_matrix(execution_prices_df, "execution_prices")
    target_weights = to_2d_matrix(target_weights_df, "target_weights")

    asset_returns = compute_simple_returns(prices)
    _validate_positive_prices(execution_prices, "execution_prices")
    held_weights = apply_execution_lag(target_weights, lag + 1)
    safe_weights = np.nan_to_num(held_weights, nan=0.0)

    t_len, n_assets = prices.shape

    shares = np.zeros((t_len, n_assets), dtype=float)
    trade_shares = np.zeros((t_len, n_assets), dtype=float)
    trade_costs_by_asset = np.zeros((t_len, n_assets), dtype=float)
    trade_notional = np.zeros(t_len, dtype=float)
    cash = np.zeros(t_len, dtype=float)
    equity = np.zeros(t_len, dtype=float)
    equity_pre_trade = np.zeros(t_len, dtype=float)
    financing_pnl = np.zeros(t_len, dtype=float)
    borrow_cost = np.zeros(t_len, dtype=float)

    cash_rate = _resolve_rate(financing.cash_rate_annual, index, "cash_rate_annual")
    borrow_rate = _resolve_rate(
        financing.borrow_rate_annual, index, "borrow_rate_annual"
    )

    current_shares = np.zeros(n_assets, dtype=float)
    current_cash = float(execution.initial_equity)
    last_target_weights: Optional[np.ndarray] = None

    equity_pre_trade[0] = current_cash
    cash[0] = current_cash
    equity[0] = current_cash

    for t in range(1, t_len):
        weights_t = safe_weights[t]
        mark_prices_prev = prices[t - 1]
        mark_prices = prices[t]
        exec_prices = execution_prices[t - 1]

        equity_pre = current_cash + np.sum(current_shares * mark_prices_prev)
        equity_pre_trade[t] = equity_pre

        if last_target_weights is None:
            weights_changed = True
        else:
            weights_changed = not np.allclose(weights_t, last_target_weights, rtol=0, atol=0)

        if execution.rebalance_each_bar or weights_changed:
            dollar_target = weights_t * equity_pre
            shares_target = dollar_target / exec_prices
            if not execution.allow_fractional_shares:
                shares_target = np.round(shares_target)
            trade_shares_t = shares_target - current_shares
        else:
            shares_target = current_shares
            trade_shares_t = np.zeros(n_assets, dtype=float)

        trade_notional_t = np.abs(trade_shares_t) * exec_prices
        trade_notional[t] = trade_notional_t.sum()

        if trade_cost_model is None:
            trade_costs_t = np.zeros((1, n_assets), dtype=float)
        else:
            trade_costs_t = trade_cost_model.compute_cash_costs(
                trade_shares_t.reshape(1, -1),
                exec_prices.reshape(1, -1),
                meta={"equity": equity_pre, "t": t},
            )
            trade_costs_t = _coerce_trade_costs_2d(trade_costs_t, (1, n_assets))

        total_trade_cost = trade_costs_t.sum()

        current_cash = current_cash - np.sum(trade_shares_t * exec_prices) - total_trade_cost
        current_shares = shares_target

        cash_interest = current_cash * cash_rate[t - 1] / financing.periods_per_year
        short_notional = np.sum(np.maximum(-current_shares, 0.0) * mark_prices_prev)
        borrow_cost_t = short_notional * borrow_rate[t - 1] / financing.periods_per_year
        current_cash = current_cash + cash_interest - borrow_cost_t

        financing_pnl[t] = cash_interest
        borrow_cost[t] = borrow_cost_t

        shares[t] = current_shares
        trade_shares[t] = trade_shares_t
        trade_costs_by_asset[t] = trade_costs_t[0]
        cash[t] = current_cash
        equity[t] = current_cash + np.sum(current_shares * mark_prices)

        last_target_weights = weights_t

    net_returns = np.zeros(t_len, dtype=float)
    if t_len > 1:
        denom = equity[:-1]
        net_returns[1:] = (
            np.divide(equity[1:], denom, out=np.full_like(denom, np.nan), where=denom != 0)
            - 1.0
        )

    trade_costs_cash = trade_costs_by_asset.sum(axis=1)
    cost_returns = np.divide(
        trade_costs_cash,
        equity_pre_trade,
        out=np.full_like(trade_costs_cash, np.nan),
        where=equity_pre_trade != 0,
    )
    gross_returns = net_returns + cost_returns

    gross_equity = execution.initial_equity * np.cumprod(1.0 + gross_returns)
    net_equity = pd.Series(equity, index=index, name="net_equity")

    turnover = np.divide(
        trade_notional,
        equity_pre_trade,
        out=np.full_like(trade_notional, np.nan),
        where=equity_pre_trade != 0,
    )

    prices_out = _dataframe_from_array(prices, index, columns, "prices")
    execution_prices_out = _dataframe_from_array(
        execution_prices, index, columns, "execution_prices"
    )
    asset_returns_out = _dataframe_from_array(
        asset_returns, index, columns, "asset_returns"
    )
    target_weights_out = _dataframe_from_array(
        target_weights, index, columns, "target_weights"
    )
    held_weights_out = _dataframe_from_array(
        held_weights, index, columns, "held_weights"
    )
    shares_out = _dataframe_from_array(shares, index, columns, "shares")
    trade_shares_out = _dataframe_from_array(
        trade_shares, index, columns, "trade_shares"
    )
    trade_costs_by_asset_out = _dataframe_from_array(
        trade_costs_by_asset, index, columns, "trade_costs_cash_by_asset"
    )

    return BacktestResult(
        index=index,
        prices=prices_out,
        returns=asset_returns_out,
        asset_returns=asset_returns_out,
        target_position=target_weights_out,
        target_weights=target_weights_out,
        holdings=held_weights_out,
        held_weights=held_weights_out,
        trades=trade_shares_out,
        gross_returns=pd.Series(gross_returns, index=index, name="gross_returns"),
        costs=pd.Series(cost_returns, index=index, name="costs"),
        net_returns=pd.Series(net_returns, index=index, name="net_returns"),
        gross_equity=pd.Series(gross_equity, index=index, name="gross_equity"),
        net_equity=net_equity,
        turnover=pd.Series(turnover, index=index, name="turnover"),
        config={
            "lag": lag,
            "constraints": None if constraints is None else constraints.__dict__,
            "execution": {
                "initial_equity": execution.initial_equity,
                "allow_fractional_shares": execution.allow_fractional_shares,
                "rebalance_each_bar": execution.rebalance_each_bar,
                "execution_prices": None if execution.execution_prices is None else "provided",
            },
            "trade_costs": _build_trade_cost_config(trade_cost_model),
            "financing": {
                "cash_rate_annual": financing.cash_rate_annual,
                "borrow_rate_annual": financing.borrow_rate_annual,
                "periods_per_year": financing.periods_per_year,
            },
        },
        shares=shares_out,
        cash=pd.Series(cash, index=index, name="cash"),
        execution_prices=execution_prices_out,
        trade_shares=trade_shares_out,
        trade_notional=pd.Series(trade_notional, index=index, name="trade_notional"),
        trade_costs_cash=pd.Series(trade_costs_cash, index=index, name="trade_costs_cash"),
        trade_costs_cash_by_asset=trade_costs_by_asset_out,
        financing_pnl=pd.Series(financing_pnl, index=index, name="financing_pnl"),
        borrow_cost=pd.Series(borrow_cost, index=index, name="borrow_cost"),
    )
