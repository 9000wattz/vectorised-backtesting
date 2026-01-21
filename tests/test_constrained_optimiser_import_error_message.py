from __future__ import annotations

import numpy as np
import pytest

from vectorised_backtesting.optim.constraints import OptimisationConstraints
from vectorised_backtesting.optim.solvers import solve_mean_variance


def test_constrained_solver_import_error_message_when_cvxpy_missing() -> None:
    try:
        import cvxpy  # noqa: F401
    except ImportError:
        pass
    else:
        pytest.skip("cvxpy is installed")

    mu = np.array([0.01, 0.02])
    cov = np.eye(2)
    constraints = OptimisationConstraints(max_abs_weight=0.5)

    with pytest.raises(ImportError) as exc:
        solve_mean_variance(mu, cov, constraints=constraints)

    assert "vectorised-backtesting[optim]" in str(exc.value)
