from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import minimum_variance_weights


def test_ridge_improves_conditioning() -> None:
    cov = pd.DataFrame(
        np.diag([1e-6, 1.0, 2.0]), columns=["A", "B", "C"], index=["A", "B", "C"]
    )

    result_low = minimum_variance_weights(cov, net_target=1.0, ridge=1e-9)
    result_high = minimum_variance_weights(cov, net_target=1.0, ridge=1e-2)

    cond_low = float(result_low.diagnostics["condition_number"])
    cond_high = float(result_high.diagnostics["condition_number"])

    assert np.isfinite(cond_low)
    assert np.isfinite(cond_high)
    assert cond_high < cond_low
