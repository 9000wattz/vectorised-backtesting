from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Protocol

import numpy as np

from vector_bt.sim.types import Array2D, MetaData


class CostModel(Protocol):
    def compute(self, trades: Array2D, prices: Array2D, meta: MetaData) -> np.ndarray:
        """Compute per-bar costs in return space."""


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
