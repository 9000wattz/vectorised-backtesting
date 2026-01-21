from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vectorised_backtesting.optim.constraints import OptimisationConstraints
from vectorised_backtesting.optim.solvers import solve_mean_variance


pytest.importorskip("cvxpy")


def test_constrained_mean_variance_infeasible_constraints_return_infeasible_status() -> None:
    mu = pd.Series([0.02, 0.01], index=["A", "B"])
    cov = pd.DataFrame(np.eye(2) * 0.1, index=mu.index, columns=mu.index)

    constraints = OptimisationConstraints(max_abs_weight=0.1, gross_limit=0.2)
    result = solve_mean_variance(
        mu,
        cov,
        constraints=constraints,
        risk_aversion=1.0,
        net_target=1.0,
    )

    assert result.status == "infeasible"
