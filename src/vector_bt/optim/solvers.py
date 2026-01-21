from __future__ import annotations

import numpy as np
import pandas as pd

from vector_bt.optim.diagnostics import analyze_covariance
from vector_bt.optim.types import OptimisationResult


def _to_numpy_vector(mu: pd.Series | np.ndarray, n: int | None) -> np.ndarray:
    if isinstance(mu, pd.Series):
        array = mu.to_numpy(dtype=float)
    elif isinstance(mu, np.ndarray):
        array = np.asarray(mu, dtype=float)
    else:
        raise TypeError("mu must be a pandas Series or numpy ndarray")

    if array.ndim != 1:
        raise ValueError("mu must be a 1D array")
    if n is not None and array.shape[0] != n:
        raise ValueError("mu length does not match covariance dimensions")
    return array


def _to_numpy_matrix(cov: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(cov, pd.DataFrame):
        if not cov.index.equals(cov.columns):
            raise ValueError("covariance index and columns must align")
        array = cov.to_numpy(dtype=float)
    elif isinstance(cov, np.ndarray):
        array = np.asarray(cov, dtype=float)
    else:
        raise TypeError("cov must be a pandas DataFrame or numpy ndarray")

    if array.ndim != 2 or array.shape[0] != array.shape[1]:
        raise ValueError("cov must be a square 2D array")
    return array


def _resolve_asset_names(
    mu: pd.Series | np.ndarray | None, cov: pd.DataFrame | np.ndarray, n: int
) -> pd.Index:
    if isinstance(cov, pd.DataFrame):
        if cov.columns is not None:
            return cov.columns
    if isinstance(mu, pd.Series):
        return mu.index
    return pd.Index([f"asset_{i}" for i in range(n)])


def _validate_labels(mu: pd.Series | np.ndarray, cov: pd.DataFrame | np.ndarray) -> None:
    if isinstance(mu, pd.Series) and isinstance(cov, pd.DataFrame):
        if not mu.index.equals(cov.columns):
            raise ValueError("mu index must align with covariance columns")


def _validate_covariance(cov: np.ndarray) -> None:
    if not np.isfinite(cov).all():
        raise ValueError("covariance contains non-finite values")


def mean_variance_weights(
    mu: pd.Series | np.ndarray,
    cov: pd.DataFrame | np.ndarray,
    risk_aversion: float = 1.0,
    net_target: float = 0.0,
    ridge: float = 1e-8,
) -> OptimisationResult:
    """Closed form mean variance optimiser with full investment."""
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")

    cov_array = _to_numpy_matrix(cov)
    _validate_covariance(cov_array)
    _validate_labels(mu, cov)
    mu_array = _to_numpy_vector(mu, cov_array.shape[0])
    if not np.isfinite(mu_array).all():
        raise ValueError("mu contains non-finite values")

    diagnostics = analyze_covariance(cov_array, ridge)

    cov_ridge = cov_array + ridge * np.eye(cov_array.shape[0])
    ones = np.ones(cov_array.shape[0], dtype=float)
    inv_cov_mu = np.linalg.solve(cov_ridge, mu_array)
    inv_cov_ones = np.linalg.solve(cov_ridge, ones)
    denom = ones @ inv_cov_ones
    if denom == 0:
        raise ValueError("covariance leads to singular full investment constraint")

    gamma = (ones @ inv_cov_mu - risk_aversion * net_target) / denom
    weights_array = (inv_cov_mu - gamma * inv_cov_ones) / risk_aversion

    objective = float(
        mu_array @ weights_array
        - 0.5 * risk_aversion * weights_array @ cov_ridge @ weights_array
    )

    asset_names = _resolve_asset_names(mu, cov, cov_array.shape[0])
    weights = pd.Series(weights_array, index=asset_names, name="weight")

    return OptimisationResult(
        weights=weights,
        status="ok",
        objective_value=objective,
        diagnostics=diagnostics,
    )


def minimum_variance_weights(
    cov: pd.DataFrame | np.ndarray,
    net_target: float = 0.0,
    ridge: float = 1e-8,
) -> OptimisationResult:
    """Closed form minimum variance optimiser with full investment."""
    if ridge < 0:
        raise ValueError("ridge must be non-negative")

    cov_array = _to_numpy_matrix(cov)
    _validate_covariance(cov_array)

    diagnostics = analyze_covariance(cov_array, ridge)

    cov_ridge = cov_array + ridge * np.eye(cov_array.shape[0])
    ones = np.ones(cov_array.shape[0], dtype=float)
    inv_cov_ones = np.linalg.solve(cov_ridge, ones)
    denom = ones @ inv_cov_ones
    if denom == 0:
        raise ValueError("covariance leads to singular full investment constraint")

    weights_array = net_target * inv_cov_ones / denom
    objective = float(weights_array @ cov_ridge @ weights_array)

    asset_names = _resolve_asset_names(None, cov, cov_array.shape[0])
    weights = pd.Series(weights_array, index=asset_names, name="weight")

    return OptimisationResult(
        weights=weights,
        status="ok",
        objective_value=objective,
        diagnostics=diagnostics,
    )
