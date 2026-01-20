from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class WeightConstraints:
    """Basic weight constraints applied row-wise.

    Ordering:
    1) Clip elementwise by max_abs_weight
    2) Shift rows to match net_target
    3) Rescale rows to enforce gross_limit
    """

    max_abs_weight: Optional[float] = None
    gross_limit: Optional[float] = None
    net_target: Optional[float] = None

    def apply(self, weights: pd.DataFrame) -> pd.DataFrame:
        if not isinstance(weights, pd.DataFrame):
            raise TypeError("weights must be a pandas DataFrame")

        constrained = weights.copy()

        if self.max_abs_weight is not None:
            constrained = constrained.clip(
                lower=-self.max_abs_weight, upper=self.max_abs_weight
            )

        if self.net_target is not None:
            row_sum = constrained.sum(axis=1)
            n_assets = constrained.shape[1]
            shift = (self.net_target - row_sum) / n_assets
            constrained = constrained.add(shift, axis=0)

        if self.gross_limit is not None:
            gross = constrained.abs().sum(axis=1)
            scale = gross.copy()
            scale[gross == 0] = 1.0
            scale = (self.gross_limit / scale).clip(upper=1.0)
            constrained = constrained.mul(scale, axis=0)

        return constrained
