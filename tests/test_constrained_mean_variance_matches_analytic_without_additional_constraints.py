from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vectorised_backtesting.optim.constraints import OptimisationConstraints
from vectorised_backtesting.optim.solvers import mean_variance_weights, solve_mean_variance


pytest.importorskip("cvxpy")


def test_constrained_mean_variance_matches_analytic_without_additional_constraints() -> None:
    mu = pd.Series([0.05, 0.02, 0.03], index=["A", "B", "C"])
    cov = pd.DataFrame(
        [[0.1, 0.02, 0.01], [0.02, 0.08, 0.0], [0.01, 0.0, 0.05]],
        index=mu.index,
        columns=mu.index,
    )

    analytic = mean_variance_weights(mu, cov, risk_aversion=2.0, net_target=0.0)
    constrained = solve_mean_variance(
        mu,
        cov,
        constraints=OptimisationConstraints(),
        risk_aversion=2.0,
        net_target=0.0,
    )

    assert np.allclose(analytic.weights.values, constrained.weights.values, atol=1e-6)
