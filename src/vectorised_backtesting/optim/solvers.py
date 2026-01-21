from __future__ import annotations

import time
from typing import Optional

import numpy as np
import pandas as pd

from vectorised_backtesting.optim.constraints import OptimisationConstraints
from vectorised_backtesting.optim.diagnostics import (
    analyze_covariance,
    condition_number,
    constraint_slack,
    exposure_vector,
    gross_exposure,
    max_abs_weight,
    net_exposure,
)
from vectorised_backtesting.optim.types import OptimisationResult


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


def _objective_value(
    mu: np.ndarray,
    cov: np.ndarray,
    weights: np.ndarray,
    risk_aversion: float,
    l2_reg: float,
) -> float:
    return float(
        mu @ weights
        - 0.5 * risk_aversion * weights @ cov @ weights
        - 0.5 * l2_reg * (weights @ weights)
    )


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


def solve_mean_variance(
    mu: pd.Series | np.ndarray,
    cov: pd.DataFrame | np.ndarray,
    constraints: OptimisationConstraints | None = None,
    risk_aversion: float = 1.0,
    net_target: float = 0.0,
    l2_reg: float = 0.0,
    ridge: float = 1e-8,
    solver: str | None = None,
    solver_opts: dict | None = None,
) -> OptimisationResult:
    """Solve a constrained mean variance optimisation problem."""
    if risk_aversion <= 0:
        raise ValueError("risk_aversion must be positive")
    if ridge < 0:
        raise ValueError("ridge must be non-negative")
    if l2_reg < 0:
        raise ValueError("l2_reg must be non-negative")

    cov_array = _to_numpy_matrix(cov)
    _validate_covariance(cov_array)
    _validate_labels(mu, cov)
    mu_array = _to_numpy_vector(mu, cov_array.shape[0])
    if not np.isfinite(mu_array).all():
        raise ValueError("mu contains non-finite values")

    asset_names = _resolve_asset_names(mu, cov, cov_array.shape[0])

    if constraints is None:
        cov_adjusted = cov_array
        if l2_reg > 0:
            cov_adjusted = cov_array + (l2_reg / risk_aversion) * np.eye(cov_array.shape[0])

        result = mean_variance_weights(
            mu=mu,
            cov=cov_adjusted,
            risk_aversion=risk_aversion,
            net_target=net_target,
            ridge=ridge,
        )
        weights = result.weights
        objective = _objective_value(mu_array, cov_array + ridge * np.eye(cov_array.shape[0]), weights.to_numpy(dtype=float), risk_aversion, l2_reg)

        diagnostics = dict(result.diagnostics)
        diagnostics.update(
            {
                "gross_exposure": gross_exposure(weights),
                "net_exposure": net_exposure(weights),
                "max_abs_weight": max_abs_weight(weights),
            }
        )
        return OptimisationResult(
            weights=weights,
            status=result.status,
            objective_value=objective,
            diagnostics=diagnostics,
            solver_status="ok",
            solver_name="analytic",
            constraint_slack=constraint_slack(weights, None, net_target),
        )

    return _solve_mean_variance_cvxpy(
        mu_array=mu_array,
        cov_array=cov_array,
        asset_names=asset_names,
        constraints=constraints,
        risk_aversion=risk_aversion,
        net_target=net_target,
        l2_reg=l2_reg,
        ridge=ridge,
        solver=solver,
        solver_opts=solver_opts,
    )


def _import_cvxpy():
    try:
        import cvxpy as cp
    except ImportError as exc:
        raise ImportError(
            "cvxpy is required for the constrained optimiser. Install with pip install \"vectorised-backtesting[optim]\""
        ) from exc
    return cp


def _solve_mean_variance_cvxpy(
    mu_array: np.ndarray,
    cov_array: np.ndarray,
    asset_names: pd.Index,
    constraints: OptimisationConstraints,
    risk_aversion: float,
    net_target: float,
    l2_reg: float,
    ridge: float,
    solver: str | None,
    solver_opts: dict | None,
) -> OptimisationResult:
    cp = _import_cvxpy()

    n_assets = cov_array.shape[0]
    cov_ridge = cov_array + ridge * np.eye(n_assets)

    weights_var = cp.Variable(n_assets)
    objective = cp.Maximize(
        mu_array @ weights_var
        - 0.5 * risk_aversion * cp.quad_form(weights_var, cov_ridge)
        - 0.5 * l2_reg * cp.sum_squares(weights_var)
    )

    cvx_constraints = [cp.sum(weights_var) == net_target]

    if constraints.max_abs_weight is not None:
        cvx_constraints.append(cp.abs(weights_var) <= constraints.max_abs_weight)
    if constraints.min_weight is not None:
        cvx_constraints.append(weights_var >= constraints.min_weight)
    if constraints.max_weight is not None:
        cvx_constraints.append(weights_var <= constraints.max_weight)
    if constraints.gross_limit is not None:
        cvx_constraints.append(cp.norm1(weights_var) <= constraints.gross_limit)

    groups = constraints.resolve_groups(asset_names) if constraints.groups is not None else None
    if constraints.group_gross_limits is not None:
        if groups is None:
            raise ValueError("group_gross_limits requires groups")
        for group, limit in constraints.group_gross_limits.items():
            idx = np.where(groups.to_numpy() == group)[0]
            if idx.size == 0:
                raise ValueError("group_gross_limits references unknown group")
            cvx_constraints.append(cp.norm1(weights_var[idx]) <= limit)

    if constraints.group_net_limits is not None:
        if groups is None:
            raise ValueError("group_net_limits requires groups")
        for group, bounds in constraints.group_net_limits.items():
            idx = np.where(groups.to_numpy() == group)[0]
            if idx.size == 0:
                raise ValueError("group_net_limits references unknown group")
            cvx_constraints.append(cp.sum(weights_var[idx]) >= bounds[0])
            cvx_constraints.append(cp.sum(weights_var[idx]) <= bounds[1])

    exposure_info = constraints.resolve_exposures(asset_names) if constraints.exposures is not None else None
    if exposure_info is not None:
        exposures, targets, tolerances = exposure_info
        exp_matrix = exposures.to_numpy(dtype=float)
        cvx_constraints.append(
            cp.abs(exp_matrix.T @ weights_var - targets.to_numpy(dtype=float))
            <= tolerances.to_numpy(dtype=float)
        )

    problem = cp.Problem(objective, cvx_constraints)
    solver_opts = solver_opts or {}

    start_time = time.time()
    try:
        problem.solve(solver=solver, **solver_opts)
    except Exception as exc:  # pragma: no cover - solver errors are backend specific
        weights = pd.Series([np.nan] * n_assets, index=asset_names, name="weight")
        diagnostics = analyze_covariance(cov_array, ridge)
        diagnostics["solver_error"] = str(exc)
        return OptimisationResult(
            weights=weights,
            status="solver_error",
            objective_value=None,
            diagnostics=diagnostics,
            solver_status="solver_error",
            solver_name=solver,
            constraint_slack=None,
        )
    solve_time = time.time() - start_time

    status = problem.status or "unknown"
    if status in {"optimal", "optimal_inaccurate"}:
        overall_status = "ok"
    elif status in {"infeasible", "infeasible_inaccurate"}:
        overall_status = "infeasible"
    else:
        overall_status = "solver_error"

    if weights_var.value is None:
        weights = pd.Series([np.nan] * n_assets, index=asset_names, name="weight")
    else:
        weights = pd.Series(weights_var.value, index=asset_names, name="weight")

    diagnostics = analyze_covariance(cov_array, ridge)
    diagnostics.update(
        {
            "solver_name": problem.solver_stats.solver_name if problem.solver_stats else solver,
            "solve_time": solve_time,
            "condition_number": condition_number(cov_ridge),
            "gross_exposure": gross_exposure(weights),
            "net_exposure": net_exposure(weights),
            "max_abs_weight": max_abs_weight(weights),
        }
    )

    if exposure_info is not None and weights_var.value is not None:
        exposures, targets, _ = exposure_info
        realised = exposure_vector(exposures, weights)
        diagnostics["realised_exposures"] = realised.to_dict()
        diagnostics["exposure_targets"] = targets.to_dict()

    slack = None
    if overall_status == "ok" and weights_var.value is not None:
        slack = constraint_slack(weights, constraints, net_target)

    objective_value = None
    if weights_var.value is not None and overall_status == "ok":
        objective_value = _objective_value(
            mu_array,
            cov_ridge,
            weights.to_numpy(dtype=float),
            risk_aversion,
            l2_reg,
        )

    solver_name = problem.solver_stats.solver_name if problem.solver_stats else solver

    return OptimisationResult(
        weights=weights,
        status=overall_status,
        objective_value=objective_value,
        diagnostics=diagnostics,
        solver_status=status,
        solver_name=solver_name,
        constraint_slack=slack,
    )
