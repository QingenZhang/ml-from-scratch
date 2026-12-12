"""Pieces shared by the Module 1 regressors.

Centring for the closed-form models' intercept (:func:`center_data`, as in
scikit-learn), the :class:`LinearModel` base that gives a model ``predict``
and ``score``, and :func:`solve_svd`, the minimum-norm least-squares solve
that OLS and LWR share. Input checks and the ones column (``check_Xy``,
``add_intercept``) live in :mod:`mlfs.core.validation`. Nothing here imports
another ``mlfs.linear`` file.

Design: ``design/linear/base.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.metrics import r2_score
from mlfs.core.validation import check_X, check_Xy

Array = np.ndarray


def center_data(X, y, fit_intercept: bool = True):
    """Centre ``X`` and ``y`` so the slope can be solved without an intercept.

    Returns ``(Xc, yc, x_mean, y_mean)``; the intercept is later recovered as
    ``y_mean - x_mean @ coef``. With ``fit_intercept=False`` the copies are
    returned uncentred and the means are zero.
    """
    X, y = check_Xy(X, y)
    if not fit_intercept:
        return X, y, np.zeros(X.shape[1]), 0.0
    x_mean = X.mean(axis=0)
    y_mean = float(y.mean())
    return X - x_mean, y - y_mean, x_mean, y_mean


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
        X = check_X(X, n_features=self.coef_.shape[0])
        return X @ self.coef_ + self.intercept_

    def score(self, X, y) -> float:
        """R^2 of the predictions on ``(X, y)``."""
        return r2_score(np.asarray(y, dtype=float), self.predict(X))
