"""Ordinary least squares in closed form: normal equations, QR and SVD.

The three solvers agree on well-conditioned data. On ill-conditioned data the
normal equations lose accuracy first, because ``kappa(X^T X) = kappa(X)^2``,
while QR and SVD work on ``X`` directly. Only the SVD solver handles a
rank-deficient ``X`` (including ``p > n``), where it returns the
minimum-norm least-squares solution.

Design: ``design/linear/ols.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.numerics import cholesky_solve, solve_triangular
from mlfs.linear.base import LinearModel, center_data, check_Xy

Array = np.ndarray

SOLVERS = ("normal", "qr", "svd")


def solve_normal(X, y) -> Array:
    """Solve ``X^T X b = X^T y`` by Cholesky. Raises ``LinAlgError`` if rank-deficient."""
    X, y = check_Xy(X, y)
    if X.shape[1] > X.shape[0]:
        raise np.linalg.LinAlgError(
            f"X^T X is singular when p > n (p={X.shape[1]}, n={X.shape[0]})"
        )
    return cholesky_solve(X.T @ X, X.T @ y)


def solve_qr(X, y) -> Array:
    """Thin QR ``X = QR``, then back substitution on ``R b = Q^T y``."""
    X, y = check_Xy(X, y)
    n, p = X.shape
    if p > n:
        raise np.linalg.LinAlgError(f"QR least squares needs p <= n (p={p}, n={n})")
    Q, R = np.linalg.qr(X)  # Q (n, p), R (p, p) upper triangular
    diag = np.abs(np.diag(R))
    if p and diag.min() <= p * np.finfo(float).eps * diag.max():
        raise np.linalg.LinAlgError("X is rank-deficient to working precision")
    return solve_triangular(R, Q.T @ y, lower=False)


def solve_svd(X, y, rcond: Optional[float] = None) -> tuple[Array, int, Array]:
    """Minimum-norm least squares via the thin SVD ``X = U S V^T``.

    Singular values at most ``rcond * s_max`` are treated as zero. Returns
    ``(coef, rank, s)``.
    """
    X, y = check_Xy(X, y)
    n, p = X.shape
    if rcond is None:
        rcond = max(n, p) * np.finfo(float).eps
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    if s.size == 0:
        return np.zeros(p), 0, s
    keep = s > rcond * s[0]
    # b = V S^+ U^T y, using only the kept directions
    coef = Vt[keep].T @ ((U[:, keep].T @ y) / s[keep])
    return coef, int(keep.sum()), s


class LinearRegression(LinearModel):
    """Ordinary least squares, ``min 1/2 mean((X b + b0 - y)^2)``, in closed form.

    ``solver`` is ``"normal"``, ``"qr"`` or ``"svd"`` (the default, and the
    only one that handles ``p > n``).
    """

    def __init__(self, solver: str = "svd", fit_intercept: bool = True,
                 rcond: Optional[float] = None):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        self.solver = solver
        self.fit_intercept = fit_intercept
        self.rcond = rcond

    def fit(self, X, y) -> "LinearRegression":
        Xc, yc, x_mean, y_mean = center_data(X, y, self.fit_intercept)
        self.singular_values_ = None
        if self.solver == "normal":
            coef, self.rank_ = solve_normal(Xc, yc), Xc.shape[1]
        elif self.solver == "qr":
            coef, self.rank_ = solve_qr(Xc, yc), Xc.shape[1]
        else:
            coef, self.rank_, self.singular_values_ = solve_svd(Xc, yc, self.rcond)
        self.coef_ = coef
        self.intercept_ = float(y_mean - x_mean @ coef)
        return self
