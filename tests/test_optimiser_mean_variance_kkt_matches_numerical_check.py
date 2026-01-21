from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting import mean_variance_weights


def _objective(mu: np.ndarray, cov: np.ndarray, w: np.ndarray, risk_aversion: float) -> float:
    return float(mu @ w - 0.5 * risk_aversion * w @ cov @ w)


def test_mean_variance_kkt_matches_constraint_and_stationarity() -> None:
    rng = np.random.default_rng(42)
    assets = ["A", "B", "C", "D"]
    mu = pd.Series(rng.normal(0.05, 0.02, size=len(assets)), index=assets)
    base = rng.normal(size=(len(assets), len(assets)))
    cov = pd.DataFrame(base @ base.T, index=assets, columns=assets)

    risk_aversion = 2.5
    net_target = 1.0
    result = mean_variance_weights(mu, cov, risk_aversion=risk_aversion, net_target=net_target, ridge=1e-6)

    weights = result.weights.values
    assert np.isclose(weights.sum(), net_target, atol=1e-8)

    cov_ridge = cov.values + 1e-6 * np.eye(len(assets))
    base_obj = _objective(mu.values, cov_ridge, weights, risk_aversion)

    for _ in range(20):
        direction = rng.normal(size=len(assets))
        direction -= direction.mean()
        direction /= np.linalg.norm(direction)
        step = 1e-4
        trial = weights + step * direction
        trial -= (trial.sum() - net_target) / len(assets)
        trial_obj = _objective(mu.values, cov_ridge, trial, risk_aversion)
        assert trial_obj <= base_obj + 1e-8
