from __future__ import annotations

from dataclasses import dataclass

import pandas as pd


@dataclass(frozen=True)
class OptimisationResult:
    weights: pd.Series
    status: str
    objective_value: float | None
    diagnostics: dict[str, float | str]

    def to_frame(self) -> pd.DataFrame:
        """Return weights as a DataFrame with metadata in attrs."""
        frame = self.weights.to_frame(name="weight")
        frame.attrs["status"] = self.status
        frame.attrs["objective_value"] = self.objective_value
        frame.attrs["diagnostics"] = dict(self.diagnostics)
        return frame
