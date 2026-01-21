from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vectorised_backtesting.optim.constraints import OptimisationConstraints
from vectorised_backtesting.optim.solvers import solve_mean_variance


pytest.importorskip("cvxpy")


def test_constrained_mean_variance_respects_box_and_gross_limits() -> None:
    mu = pd.Series([0.04, 0.03, 0.02, 0.01], index=["A", "B", "C", "D"])
    cov = pd.DataFrame(np.eye(4) * 0.05, index=mu.index, columns=mu.index)

    constraints = OptimisationConstraints(max_abs_weight=0.25, gross_limit=0.6)
    result = solve_mean_variance(
        mu,
        cov,
        constraints=constraints,
        risk_aversion=1.0,
        net_target=0.0,
    )

    assert result.status == "ok"
    assert np.max(np.abs(result.weights.values)) <= 0.25 + 1e-6
    assert np.sum(np.abs(result.weights.values)) <= 0.6 + 1e-6
