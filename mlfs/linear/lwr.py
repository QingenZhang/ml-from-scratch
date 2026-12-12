"""Locally weighted linear regression (notes 1.4).

To predict at a query ``x``, fit a weighted least-squares line with weights
``w_i = exp(-||x_i - x||^2 / (2 tau^2))`` and evaluate it at ``x``. The model
is non-parametric: ``fit`` only stores the data, and every prediction solves
its own weighted problem.

Design: ``design/linear/lwr.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.kernels import squared_distances
from mlfs.core.metrics import r2_score
from mlfs.linear.base import add_intercept, check_Xy
from mlfs.linear.ols import solve_svd

Array = np.ndarray


def _check_tau(tau: float) -> float:
    if not tau > 0:
        raise ValueError(f"tau must be positive, got {tau}")
    return float(tau)


def lwr_weights(X_train, X_query, tau: float) -> Array:
    """Gaussian weights, shape ``(m, n)``, each row scaled so its maximum is 1.

    Row ``j`` is ``exp(-(d2_ji - min_k d2_jk) / (2 tau^2))``. A weighted
    least-squares solution is unchanged by scaling all its weights by one
    constant, so the shift changes no answer but stops every weight from
    underflowing to zero for a far query or a small ``tau``.
    """
    tau = _check_tau(tau)
    X_train = np.asarray(X_train, dtype=float)
    X_query = np.asarray(X_query, dtype=float)
    if X_train.ndim != 2 or X_query.ndim != 2 or X_train.shape[1] != X_query.shape[1]:
        raise ValueError(
            f"X_train {X_train.shape} and X_query {X_query.shape} must be 2-d "
            "with the same number of columns"
        )
    D = squared_distances(X_query, X_train)  # (m, n)
    D -= D.min(axis=1, keepdims=True)
    return np.exp(-D / (2.0 * tau**2))


def _solve_weighted(A: Array, y: Array, w: Array, rcond) -> Array:
    """``argmin_theta sum_i w_i (A_i theta - y_i)^2`` via the SVD of ``sqrt(w) A``."""
    sw = np.sqrt(w)
    theta, _, _ = solve_svd(A * sw[:, None], y * sw, rcond)
    return theta


class LocallyWeightedRegression:
    """Locally weighted linear regression with Gaussian weights of bandwidth ``tau``."""

    def __init__(self, tau: float = 1.0, fit_intercept: bool = True,
                 rcond: Optional[float] = None):
        self.tau = _check_tau(tau)
        self.fit_intercept = fit_intercept
        self.rcond = rcond

    def fit(self, X, y) -> "LocallyWeightedRegression":
        """Store copies of the training data; nothing else to learn."""
        self.X_, self.y_ = check_Xy(X, y)
        self._A = add_intercept(self.X_, self.fit_intercept)
        return self

    def _check_query(self, X) -> Array:
        if not hasattr(self, "X_"):
            raise RuntimeError("LocallyWeightedRegression is not fitted; call fit first")
        X = np.asarray(X, dtype=float)
        if X.ndim != 2 or X.shape[1] != self.X_.shape[1]:
            raise ValueError(f"X must have shape (m, {self.X_.shape[1]}), got {X.shape}")
        return X

    def _split(self, theta: Array) -> tuple[Array, float]:
        if self.fit_intercept:
            return theta[1:], float(theta[0])
        return theta, 0.0

    def local_fit(self, x) -> tuple[Array, float]:
        """The weighted least-squares line at one query ``x`` of shape ``(p,)``:
        returns ``(coef, intercept)``."""
        x = self._check_query(np.asarray(x, dtype=float).reshape(1, -1))
        w = lwr_weights(self.X_, x, self.tau)[0]
        return self._split(_solve_weighted(self._A, self.y_, w, self.rcond))

    def predict(self, X) -> Array:
        """Each query's own local line evaluated at that query, shape ``(m,)``."""
        X = self._check_query(X)
        W = lwr_weights(self.X_, X, self.tau)  # all weights at once
        out = np.empty(X.shape[0])
        for j in range(X.shape[0]):  # one weighted problem per query: inherent
            coef, b = self._split(_solve_weighted(self._A, self.y_, W[j], self.rcond))
            out[j] = X[j] @ coef + b
        return out

    def score(self, X, y) -> float:
        """R^2 of the predictions on ``(X, y)``."""
        return r2_score(np.asarray(y, dtype=float), self.predict(X))
