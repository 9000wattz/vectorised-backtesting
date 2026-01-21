from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import minimum_variance_weights


def test_minimum_variance_diagonal_covariance_matches_inverse_variance() -> None:
    cov = pd.DataFrame(
        np.diag([1.0, 4.0, 9.0]), columns=["A", "B", "C"], index=["A", "B", "C"]
    )
    result = minimum_variance_weights(cov, net_target=1.0, ridge=0.0)

    inv_var = np.array([1.0, 0.25, 1.0 / 9.0])
    expected = inv_var / inv_var.sum()

    assert np.allclose(result.weights.values, expected, rtol=1e-6, atol=1e-6)
    assert np.isclose(result.weights.sum(), 1.0)
