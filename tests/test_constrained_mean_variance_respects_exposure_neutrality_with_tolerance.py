from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from vectorised_backtesting.optim.constraints import OptimisationConstraints
from vectorised_backtesting.optim.solvers import solve_mean_variance


pytest.importorskip("cvxpy")


def test_constrained_mean_variance_respects_exposure_neutrality_with_tolerance() -> None:
    assets = ["A", "B", "C"]
    mu = pd.Series([0.05, 0.01, 0.03], index=assets)
    cov = pd.DataFrame(np.eye(3) * 0.1, index=assets, columns=assets)

    exposures = pd.DataFrame(
        {
            "market": [1.0, 1.0, 1.0],
            "value": [1.0, -1.0, 0.0],
        },
        index=assets,
    )
    targets = pd.Series({"market": 0.0, "value": 0.0})
    tolerances = pd.Series({"market": 1e-6, "value": 1e-6})

    constraints = OptimisationConstraints(
        exposures=exposures,
        exposure_targets=targets,
        exposure_tolerances=tolerances,
    )

    result = solve_mean_variance(
        mu,
        cov,
        constraints=constraints,
        risk_aversion=1.0,
        net_target=0.0,
    )

    realised = exposures.T @ result.weights
    assert np.allclose(realised.values, 0.0, atol=1e-5)
