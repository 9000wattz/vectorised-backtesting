from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class OptimisationResult:
    weights: pd.Series
    status: str
    objective_value: float | None
    diagnostics: dict[str, Any]
    solver_status: str | None = None
    solver_name: str | None = None
    constraint_slack: dict[str, Any] | None = None

    def to_frame(self) -> pd.DataFrame:
        """Return weights as a DataFrame with metadata in attrs."""
        frame = self.weights.to_frame(name="weight")
        frame.attrs["status"] = self.status
        frame.attrs["objective_value"] = self.objective_value
        frame.attrs["diagnostics"] = dict(self.diagnostics)
        frame.attrs["solver_status"] = self.solver_status
        frame.attrs["solver_name"] = self.solver_name
        frame.attrs["constraint_slack"] = (
            dict(self.constraint_slack) if self.constraint_slack is not None else None
        )
        return frame

    def summary_frame(self) -> pd.DataFrame:
        """Return a one-row summary DataFrame for logging."""
        summary = {
            "status": self.status,
            "solver_status": self.solver_status,
            "solver_name": self.solver_name,
            "objective_value": self.objective_value,
        }
        for key, value in self.diagnostics.items():
            if isinstance(value, (int, float, str)):
                summary[key] = value
        return pd.DataFrame([summary])
