from __future__ import annotations

import numpy as np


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
