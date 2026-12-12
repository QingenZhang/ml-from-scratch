"""Ridge regression in closed form: Cholesky (primal or dual) and SVD.

Minimises ``||y - X b - b0||^2 + alpha ||b||^2`` (scikit-learn's convention: a
sum of squares, intercept unpenalised). The SVD form shows the shrinkage
directly: each singular direction of ``X`` is scaled by ``s^2 / (s^2 + alpha)``.

Design: ``design/linear/ridge.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.numerics import cholesky_solve
from mlfs.core.validation import check_Xy
from mlfs.linear.base import LinearModel, center_data

Array = np.ndarray

SOLVERS = ("cholesky", "svd")


def _ridge_cholesky(X: Array, y: Array, alpha: float) -> Array:
    """Primal ``(X^T X + aI) b = X^T y`` when ``p <= n``, else dual ``b = X^T (X X^T + aI)^-1 y``."""
    n, p = X.shape
    if p <= n:
        return cholesky_solve(X.T @ X + alpha * np.eye(p), X.T @ y)
    return X.T @ cholesky_solve(X @ X.T + alpha * np.eye(n), y)


def _ridge_svd(X: Array, y: Array, alpha: float) -> Array:
    """``b = V diag(s / (s^2 + a)) U^T y``, dropping singular values below the cutoff."""
    n, p = X.shape
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if s.size == 0:
        return np.zeros(p)
    keep = s > max(n, p) * np.finfo(float).eps * s[0]
    s, U, Vt = s[keep], U[:, keep], Vt[keep]
    return Vt.T @ ((s / (s**2 + alpha)) * (U.T @ y))


def ridge_solve(X, y, alpha: float, solver: str = "cholesky") -> Array:
    """Minimiser of ``||y - X b||^2 + alpha ||b||^2`` for centred data."""
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    if solver not in SOLVERS:
        raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
    X, y = check_Xy(X, y)
    if solver == "cholesky":
        return _ridge_cholesky(X, y, float(alpha))
    return _ridge_svd(X, y, float(alpha))


class Ridge(LinearModel):
    """Ridge regression with an unpenalised intercept.

    ``alpha`` multiplies ``||b||^2`` against the *sum* of squared residuals,
    as in ``sklearn.linear_model.Ridge`` (``n`` times the averaged-loss alpha).
    """

    def __init__(self, alpha: float = 1.0, solver: str = "cholesky",
                 fit_intercept: bool = True):
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        self.alpha = alpha
        self.solver = solver
        self.fit_intercept = fit_intercept

    def fit(self, X, y) -> "Ridge":
        Xc, yc, x_mean, y_mean = center_data(X, y, self.fit_intercept)
        coef = ridge_solve(Xc, yc, self.alpha, self.solver)
        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef)
        return self
