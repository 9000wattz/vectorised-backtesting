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
                prices = self.prices.stack().reindex(trade_index).values
            else:
                prices = np.repeat(self.prices.values, trades_df.shape[1])[mask.values.flatten()]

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
        prices = self.prices[trade_mask].values
        costs = self.costs[trade_mask].values if isinstance(self.costs, pd.Series) else self.costs[trade_mask].values

        return pd.DataFrame(
            {
                "time": trades.index,
                "trade_size": trades.values,
                "side": sides,
                "price": prices,
                "estimated_cost": costs,
            }
        ).reset_index(drop=True)
