from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from vectorised_backtesting.optim.constraints import OptimisationConstraints


def analyze_covariance(
    cov: np.ndarray,
    ridge: float,
    symmetry_tol: float = 1e-8,
    psd_tol: float = 1e-10,
) -> dict[str, float | str]:
    """Return basic diagnostics for a covariance matrix."""
    if not np.isfinite(cov).all():
        raise ValueError("covariance contains non-finite values")

    symmetric_error = np.max(np.abs(cov - cov.T))
    symmetric = float(symmetric_error <= symmetry_tol)

    eigenvalues = np.linalg.eigvalsh(cov)
    min_eigenvalue = float(np.min(eigenvalues)) if eigenvalues.size else float("nan")
    psd = float(min_eigenvalue >= -psd_tol)

    cov_ridge = cov + ridge * np.eye(cov.shape[0])
    condition = float(np.linalg.cond(cov_ridge))

    return {
        "condition_number": condition,
        "symmetric": symmetric,
        "min_eigenvalue": min_eigenvalue,
        "positive_semidefinite": psd,
    }


def condition_number(cov_ridge: np.ndarray) -> float:
    return float(np.linalg.cond(cov_ridge))


def gross_exposure(weights: pd.Series) -> float:
    return float(np.sum(np.abs(weights.values)))


def net_exposure(weights: pd.Series) -> float:
    return float(np.sum(weights.values))


def max_abs_weight(weights: pd.Series) -> float:
    if weights.empty:
        return float("nan")
    return float(np.max(np.abs(weights.values)))


def exposure_vector(exposures: pd.DataFrame, weights: pd.Series) -> pd.Series:
    aligned = exposures.reindex(weights.index)
    values = aligned.to_numpy(dtype=float).T @ weights.to_numpy(dtype=float)
    return pd.Series(values, index=aligned.columns, name="exposure")


def group_net_exposure(weights: pd.Series, groups: pd.Series) -> pd.Series:
    grouped = weights.groupby(groups)
    return grouped.sum()


def group_gross_exposure(weights: pd.Series, groups: pd.Series) -> pd.Series:
    grouped = weights.abs().groupby(groups)
    return grouped.sum()


def constraint_slack(
    weights: pd.Series,
    constraints: OptimisationConstraints | None,
    net_target: float,
) -> dict[str, Any]:
    if constraints is None:
        return {"net_target_slack": float(abs(weights.sum() - net_target))}

    report: dict[str, Any] = {
        "net_target_slack": float(abs(weights.sum() - net_target))
    }

    if constraints.max_abs_weight is not None:
        report["max_abs_weight_slack"] = float(
            constraints.max_abs_weight - np.max(np.abs(weights.values))
        )
    if constraints.min_weight is not None:
        report["min_weight_slack"] = float(
            np.min(weights.values - constraints.min_weight)
        )
    if constraints.max_weight is not None:
        report["max_weight_slack"] = float(
            np.min(constraints.max_weight - weights.values)
        )
    if constraints.gross_limit is not None:
        report["gross_limit_slack"] = float(
            constraints.gross_limit - np.sum(np.abs(weights.values))
        )

    groups = constraints.resolve_groups(weights.index) if constraints.groups is not None else None
    if groups is not None:
        if constraints.group_gross_limits:
            gross_by_group = group_gross_exposure(weights, groups)
            report["group_gross_slack"] = {
                group: float(limit - gross_by_group.get(group, 0.0))
                for group, limit in constraints.group_gross_limits.items()
            }
        if constraints.group_net_limits:
            net_by_group = group_net_exposure(weights, groups)
            report["group_net_slack"] = {
                group: {
                    "lower": float(net_by_group.get(group, 0.0) - bounds[0]),
                    "upper": float(bounds[1] - net_by_group.get(group, 0.0)),
                }
                for group, bounds in constraints.group_net_limits.items()
            }

    exposure_info = constraints.resolve_exposures(weights.index) if constraints.exposures is not None else None
    if exposure_info is not None:
        exposures, targets, tolerances = exposure_info
        realised = exposure_vector(exposures, weights)
        slack = {}
        for name in exposures.columns:
            slack[name] = float(
                tolerances.loc[name] - abs(realised.loc[name] - targets.loc[name])
            )
        report["exposure_slack"] = slack

    return report
