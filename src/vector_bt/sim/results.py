from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class BacktestResult:
    index: pd.Index
    prices: pd.Series | pd.DataFrame
    returns: pd.Series | pd.DataFrame
    target_position: pd.Series | pd.DataFrame
    holdings: pd.Series | pd.DataFrame
    trades: pd.Series | pd.DataFrame
    gross_returns: pd.Series
    costs: pd.Series | pd.DataFrame
    net_returns: pd.Series
    gross_equity: pd.Series
    net_equity: pd.Series
    turnover: pd.Series
    config: Dict[str, Any]
    asset_returns: Optional[pd.DataFrame] = None
    target_weights: Optional[pd.DataFrame] = None
    held_weights: Optional[pd.DataFrame] = None
    shares: Optional[pd.DataFrame] = None
    cash: Optional[pd.Series] = None
    execution_prices: Optional[pd.DataFrame] = None
    trade_shares: Optional[pd.DataFrame] = None
    trade_notional: Optional[pd.Series] = None
    trade_costs_cash: Optional[pd.Series] = None
    trade_costs_cash_by_asset: Optional[pd.DataFrame] = None
    financing_pnl: Optional[pd.Series] = None
    borrow_cost: Optional[pd.Series] = None

    def __post_init__(self) -> None:
        if isinstance(self.returns, pd.DataFrame):
            if self.asset_returns is None or self.asset_returns is not self.returns:
                object.__setattr__(self, "asset_returns", self.returns)
        elif self.asset_returns is not None and isinstance(self.asset_returns, pd.DataFrame):
            object.__setattr__(self, "returns", self.asset_returns)

        if self.target_weights is not None and isinstance(self.target_weights, pd.DataFrame):
            if self.target_position is None or self.target_position is not self.target_weights:
                object.__setattr__(self, "target_position", self.target_weights)
        elif self.target_position is not None and isinstance(self.target_position, pd.DataFrame):
            if self.target_weights is None or self.target_weights is not self.target_position:
                object.__setattr__(self, "target_weights", self.target_position)

        if self.held_weights is not None and isinstance(self.held_weights, pd.DataFrame):
            if self.holdings is None or self.holdings is not self.held_weights:
                object.__setattr__(self, "holdings", self.held_weights)
        elif self.holdings is not None and isinstance(self.holdings, pd.DataFrame):
            if self.held_weights is None or self.held_weights is not self.holdings:
                object.__setattr__(self, "held_weights", self.holdings)

    def to_frame(self) -> pd.DataFrame:
        """Return a DataFrame with core portfolio outputs."""
        if isinstance(self.trades, pd.DataFrame):
            data = {
                "gross_returns": self.gross_returns,
                "costs": self.costs,
                "net_returns": self.net_returns,
                "gross_equity": self.gross_equity,
                "net_equity": self.net_equity,
                "turnover": self.turnover,
            }
            if self.cash is not None:
                data["cash"] = self.cash
            if self.trade_notional is not None:
                data["trade_notional"] = self.trade_notional
            if self.trade_costs_cash is not None:
                data["trade_costs_cash"] = self.trade_costs_cash
            if self.financing_pnl is not None:
                data["financing_pnl"] = self.financing_pnl
            if self.borrow_cost is not None:
                data["borrow_cost"] = self.borrow_cost
            return pd.DataFrame(data, index=self.index)

        data = {
            "prices": self.prices,
            "returns": self.returns,
            "target_position": self.target_position,
            "holdings": self.holdings,
            "trades": self.trades,
            "gross_returns": self.gross_returns,
            "costs": self.costs,
            "net_returns": self.net_returns,
            "gross_equity": self.gross_equity,
            "net_equity": self.net_equity,
            "turnover": self.turnover,
        }
        return pd.DataFrame(data, index=self.index)

    def trade_log(self) -> pd.DataFrame:
        """Return a simple trade log derived from trades and prices."""
        if self.trade_shares is not None:
            trades_df = self.trade_shares
            mask = trades_df != 0
            stacked = trades_df.where(mask).stack()
            if stacked.empty:
                return pd.DataFrame(
                    columns=[
                        "time",
                        "asset",
                        "trade_shares",
                        "side",
                        "execution_price",
                        "trade_notional",
                        "estimated_cash_cost",
                    ]
                )

            trade_index = stacked.index
            trade_shares = stacked.values
            sides = np.where(trade_shares > 0, "buy", "sell")

            if self.execution_prices is not None:
                exec_price_df = self.execution_prices.shift(1)
            else:
                exec_price_df = self.prices.shift(1)
            exec_prices = exec_price_df.stack().reindex(trade_index).values

            trade_notional = np.abs(trade_shares) * exec_prices

            if self.trade_costs_cash_by_asset is not None:
                costs = (
                    self.trade_costs_cash_by_asset.stack()
                    .reindex(trade_index)
                    .fillna(0.0)
                    .values
                )
            elif self.trade_costs_cash is not None:
                costs_per_bar = self.trade_costs_cash.reindex(trades_df.index)
                if self.execution_prices is not None:
                    notional_df = trades_df.abs() * self.execution_prices.shift(1)
                else:
                    notional_df = trades_df.abs() * self.prices.shift(1)
                total_notional = notional_df.sum(axis=1).replace(0, np.nan)
                weights = (
                    notional_df.div(total_notional, axis=0)
                    .stack()
                    .reindex(trade_index)
                    .fillna(0.0)
                    .values
                )
                costs = costs_per_bar.loc[trade_index.get_level_values(0)].values * weights
            else:
                costs = np.zeros_like(trade_shares)

            return pd.DataFrame(
                {
                    "time": trade_index.get_level_values(0),
                    "asset": trade_index.get_level_values(1),
                    "trade_shares": trade_shares,
                    "side": sides,
                    "execution_price": exec_prices,
                    "trade_notional": trade_notional,
                    "estimated_cash_cost": costs,
                }
            ).reset_index(drop=True)

        if isinstance(self.trades, pd.DataFrame):
            trades_df = self.trades
            mask = trades_df != 0
            stacked = trades_df.where(mask).stack()
            if stacked.empty:
                return pd.DataFrame(
                    columns=["time", "asset", "trade_size", "side", "price", "estimated_cost"]
                )

            trade_index = stacked.index
            trade_sizes = stacked.values
            sides = np.where(trade_sizes > 0, "buy", "sell")

            if isinstance(self.prices, pd.DataFrame):
                prices = self.prices.shift(1).stack().reindex(trade_index).values
            else:
                prices = np.repeat(
                    self.prices.shift(1).values, trades_df.shape[1]
                )[mask.values.flatten()]

            if isinstance(self.costs, pd.DataFrame):
                costs = self.costs.stack().reindex(trade_index).values
            else:
                costs_series = self.costs.reindex(trades_df.index)
                turnover = trades_df.abs().sum(axis=1)
                weights = trades_df.abs().div(turnover.replace(0, np.nan), axis=0)
                weights = weights.stack().reindex(trade_index).fillna(0.0).values
                costs = costs_series.loc[trade_index.get_level_values(0)].values * weights

            return pd.DataFrame(
                {
                    "time": trade_index.get_level_values(0),
                    "asset": trade_index.get_level_values(1),
                    "trade_size": trade_sizes,
                    "side": sides,
                    "price": prices,
                    "estimated_cost": costs,
                }
            ).reset_index(drop=True)

        trade_mask = self.trades != 0
        trades = self.trades[trade_mask]
        if trades.empty:
            return pd.DataFrame(
                columns=["time", "trade_size", "side", "price", "estimated_cost"]
            )

        sides = np.where(trades.values > 0, "buy", "sell")
        prices = self.prices.shift(1)[trade_mask].values
        costs = (
            self.costs[trade_mask].values
            if isinstance(self.costs, pd.Series)
            else self.costs[trade_mask].values
        )

        return pd.DataFrame(
            {
                "time": trades.index,
                "trade_size": trades.values,
                "side": sides,
                "price": prices,
                "estimated_cost": costs,
            }
        ).reset_index(drop=True)
