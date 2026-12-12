"""Ordinary least squares in closed form: normal equations, QR and SVD.

Also home to the pieces every Module 1 regressor shares: the
:class:`LinearModel` base (``predict`` and ``score``) and
:func:`center_data` (intercept handling by centring).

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

from mlfs.core.metrics import r2_score
from mlfs.core.numerics import cholesky_solve, solve_triangular

Array = np.ndarray

SOLVERS = ("normal", "qr", "svd")


def _check_Xy(X, y) -> tuple[Array, Array]:
    """Float copies of ``X`` (2-d) and ``y`` (1-d), after checking shapes."""
    X = np.array(X, dtype=float)
    y = np.array(y, dtype=float)
    if X.ndim != 2:
        raise ValueError(f"X must be 2-d, got shape {X.shape}")
    if y.ndim != 1:
        raise ValueError(f"y must be 1-d, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
    return X, y


class LinearModel:
    """Base for models that predict ``X @ coef_ + intercept_``.

    Subclasses set ``coef_`` and ``intercept_`` in ``fit``.
    """

    def _check_fitted(self) -> None:
        if not hasattr(self, "coef_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit first")

    def predict(self, X) -> Array:
        """Predictions ``X @ coef_ + intercept_``, shape ``(n,)``."""
        self._check_fitted()
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.coef_.shape[0]:
            raise ValueError(
                f"X must have shape (n, {self.coef_.shape[0]}), got {X.shape}"
            )
        return X @ self.coef_ + self.intercept_

    def score(self, X, y) -> float:
        """R^2 of the predictions on ``(X, y)``."""
        return r2_score(np.asarray(y, dtype=float), self.predict(X))


def center_data(X, y, fit_intercept: bool = True):
    """Centre ``X`` and ``y`` so the slope can be solved without an intercept.

    Returns ``(Xc, yc, x_mean, y_mean)``; the intercept is later recovered as
    ``y_mean - x_mean @ coef``. With ``fit_intercept=False`` the copies are
    returned uncentred and the means are zero.
    """
    X, y = _check_Xy(X, y)
    if not fit_intercept:
        return X, y, np.zeros(X.shape[1]), 0.0
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    return X - x_mean, y - y_mean, x_mean, y_mean


def solve_normal(X, y) -> Array:
    """Solve ``X^T X b = X^T y`` by Cholesky. Raises ``LinAlgError`` if rank-deficient."""
    X, y = _check_Xy(X, y)
    if X.shape[1] > X.shape[0]:
        raise np.linalg.LinAlgError(
            f"X^T X is singular when p > n (p={X.shape[1]}, n={X.shape[0]})"
        )
    return cholesky_solve(X.T @ X, X.T @ y)


def solve_qr(X, y) -> Array:
    """Thin QR ``X = QR``, then back substitution on ``R b = Q^T y``."""
    X, y = _check_Xy(X, y)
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
    X, y = _check_Xy(X, y)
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
