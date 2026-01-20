from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Protocol

import numpy as np

from vector_bt.sim.types import Array2D, MetaData


class CostModel(Protocol):
    def compute(self, trades: Array2D, prices: Array2D, meta: MetaData) -> np.ndarray:
        """Compute per-bar costs in return space."""


class TradeCostModel(Protocol):
    def compute_cash_costs(
        self, trade_shares: Array2D, execution_prices: Array2D, meta: MetaData
    ) -> Array2D:
        """Compute per-asset cash costs for share trades."""


@dataclass(frozen=True)
class FixedBpsCost(CostModel):
    """Fixed basis-point cost model.

    Costs are applied on trade notional and converted to return space by
    dividing by the provided equity curve (gross equity by default).
    """

    bps: float

    def compute(self, trades: Array2D, prices: Array2D, meta: MetaData) -> Array2D:
        if trades.ndim != 2 or prices.ndim != 2:
            raise ValueError("trades and prices must be 2D arrays")

        equity = meta.get("equity")
        if equity is None:
            equity = np.ones_like(trades)
        if equity.ndim == 1:
            equity = equity.reshape(-1, 1)

        trade_notional = np.abs(trades) * prices
        cost_rate = self.bps / 1e4
        with np.errstate(divide="ignore", invalid="ignore"):
            costs = trade_notional * cost_rate / np.where(equity == 0, 1.0, equity)
        return costs

    def metadata(self) -> Dict[str, Any]:
        return {"name": "FixedBpsCost", "bps": self.bps}


@dataclass(frozen=True)
class FixedBpsOnTurnoverCost(CostModel):
    """Fixed basis-point cost on turnover for weight-based portfolios."""

    bps: float

    def compute(self, trades: Array2D, prices: Array2D, meta: MetaData) -> np.ndarray:
        if trades.ndim != 2:
            raise ValueError("trades must be a 2D array")
        turnover = np.abs(trades).sum(axis=1)
        cost_rate = self.bps / 1e4
        return turnover * cost_rate

    def metadata(self) -> Dict[str, Any]:
        return {"name": "FixedBpsOnTurnoverCost", "bps": self.bps}


@dataclass(frozen=True)
class CommissionPerShareCost(TradeCostModel):
    """Per-share commission in cash terms."""

    commission_per_share: float

    def compute_cash_costs(
        self, trade_shares: Array2D, execution_prices: Array2D, meta: MetaData
    ) -> Array2D:
        if trade_shares.ndim != 2:
            raise ValueError("trade_shares must be a 2D array")
        return np.abs(trade_shares) * self.commission_per_share

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": "CommissionPerShareCost",
            "commission_per_share": self.commission_per_share,
        }


@dataclass(frozen=True)
class HalfSpreadBpsCost(TradeCostModel):
    """Half-spread cost in basis points, applied per trade notional."""

    half_spread_bps: float

    def compute_cash_costs(
        self, trade_shares: Array2D, execution_prices: Array2D, meta: MetaData
    ) -> Array2D:
        if trade_shares.ndim != 2 or execution_prices.ndim != 2:
            raise ValueError("trade_shares and execution_prices must be 2D arrays")
        cost_rate = self.half_spread_bps / 1e4
        return np.abs(trade_shares) * execution_prices * cost_rate

    def metadata(self) -> Dict[str, Any]:
        return {"name": "HalfSpreadBpsCost", "half_spread_bps": self.half_spread_bps}


@dataclass(frozen=True)
class CompositeTradeCostModel(TradeCostModel):
    """Composite trade cost model that sums multiple cost components."""

    models: List[TradeCostModel]

    def compute_cash_costs(
        self, trade_shares: Array2D, execution_prices: Array2D, meta: MetaData
    ) -> Array2D:
        if trade_shares.ndim != 2:
            raise ValueError("trade_shares must be a 2D array")
        if not self.models:
            return np.zeros_like(trade_shares)

        total = np.zeros_like(trade_shares, dtype=float)
        for model in self.models:
            total += model.compute_cash_costs(trade_shares, execution_prices, meta)
        return total

    def metadata(self) -> Dict[str, Any]:
        return {
            "name": "CompositeTradeCostModel",
            "components": [
                model.metadata() if hasattr(model, "metadata") else model.__class__.__name__
                for model in self.models
            ],
        }
