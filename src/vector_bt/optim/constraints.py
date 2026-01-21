from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import pandas as pd


@dataclass(frozen=True)
class OptimisationConstraints:
    """Container for constrained optimiser settings.

    Constraints are applied to weights with the following semantics:
    - Budget: sum(weights) == net_target (handled by the solver)
    - max_abs_weight: abs(w_i) <= max_abs_weight
    - min_weight/max_weight: min_weight <= w_i <= max_weight
    - gross_limit: sum(abs(w_i)) <= gross_limit
    - group_gross_limits: sum(abs(w_i)) over group <= limit
    - group_net_limits: lower <= sum(w_i) over group <= upper
    - exposure constraints: abs(exposures.T @ w - target) <= tolerance
    """

    max_abs_weight: Optional[float] = None
    min_weight: Optional[float] = None
    max_weight: Optional[float] = None
    gross_limit: Optional[float] = None
    groups: pd.Series | dict[str, str] | None = None
    group_gross_limits: dict[str, float] | None = None
    group_net_limits: dict[str, tuple[float, float]] | None = None
    exposures: pd.DataFrame | None = None
    exposure_targets: pd.Series | None = None
    exposure_tolerances: pd.Series | None = None

    def resolve_groups(self, asset_names: pd.Index) -> pd.Series | None:
        if self.groups is None:
            return None
        if isinstance(self.groups, pd.Series):
            if not self.groups.index.equals(asset_names):
                raise ValueError("groups index must align with asset names")
            return self.groups.reindex(asset_names)
        if isinstance(self.groups, dict):
            missing = [name for name in asset_names if name not in self.groups]
            if missing:
                raise ValueError("groups mapping missing asset labels")
            return pd.Series(
                [self.groups[name] for name in asset_names],
                index=asset_names,
                name="group",
            )
        raise TypeError("groups must be a pandas Series or dict")

    def resolve_exposures(self, asset_names: pd.Index) -> tuple[pd.DataFrame, pd.Series, pd.Series] | None:
        if self.exposures is None:
            return None
        if not isinstance(self.exposures, pd.DataFrame):
            raise TypeError("exposures must be a pandas DataFrame")
        if not self.exposures.index.equals(asset_names):
            raise ValueError("exposures index must align with asset names")
        if self.exposure_targets is None or self.exposure_tolerances is None:
            raise ValueError("exposure_targets and exposure_tolerances are required when exposures are set")

        targets = self.exposure_targets
        tolerances = self.exposure_tolerances
        if not isinstance(targets, pd.Series) or not isinstance(tolerances, pd.Series):
            raise TypeError("exposure_targets and exposure_tolerances must be pandas Series")
        if not targets.index.equals(self.exposures.columns):
            raise ValueError("exposure_targets index must align with exposures columns")
        if not tolerances.index.equals(self.exposures.columns):
            raise ValueError("exposure_tolerances index must align with exposures columns")

        exposures = self.exposures.reindex(asset_names)
        return exposures, targets, tolerances
