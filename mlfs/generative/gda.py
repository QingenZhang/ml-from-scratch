"""Gaussian discriminant analysis (notes 4.1): LDA (shared covariance) and QDA.

Each class is modelled as ``x | y = k ~ N(mu_k, Sigma_k)`` and fitted by
closed-form maximum likelihood: class means, and the covariance divided by
``n`` (LDA, pooled) or ``n_k`` (QDA, per class). Densities are evaluated in
log space through a Cholesky factor, so no inverse or determinant is formed.

Design: ``design/generative/gda.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.numerics import cho_solve, cholesky, solve_triangular
from mlfs.generative.base import GenerativeClassifier

Array = np.ndarray

_LOG_2PI = np.log(2.0 * np.pi)
_PIVOT_TOL = 1e-12  # a covariance with condition number above about 1e12 is singular


def _class_means(X: Array, idx: Array, K: int) -> Array:
    sums = np.zeros((K, X.shape[1]))
    np.add.at(sums, idx, X)  # sums[k] = sum of the rows of class k
    return sums / np.bincount(idx, minlength=K)[:, None]


def _factor(S: Array, what: str, hint: str) -> Array:
    """Cholesky factor of ``S``; ``ValueError`` if ``S`` is singular to working precision.

    ``np.linalg.cholesky`` succeeds on an exactly singular matrix when round-off
    leaves a tiny positive pivot (1e-8 for a duplicated feature), so pivots are
    also checked: ``min L_jj^2 / max S_jj`` below ``_PIVOT_TOL`` counts as singular.
    """
    message = (f"{what} is not positive definite (too few examples or collinear "
               f"features); try {hint} > 0")
    try:
        L = cholesky(S)
    except np.linalg.LinAlgError:
        raise ValueError(message) from None
    d = np.diag(L)
    if d.size and np.min(d) ** 2 <= _PIVOT_TOL * np.max(np.diag(S)):
        raise ValueError(message)
    return L


def _gaussian_log_density(X: Array, mean: Array, chol: Array) -> Array:
    """``log N(x_i; mean, L L^T)`` for every row, from ``L`` alone."""
    Z = solve_triangular(chol, (X - mean).T, lower=True)  # (p, n): L^{-1}(x - mu)
    half_log_det = np.sum(np.log(np.diag(chol)))  # (1/2) log|Sigma|
    return -0.5 * np.sum(Z**2, axis=0) - half_log_det - 0.5 * X.shape[1] * _LOG_2PI


def _check_unit(value: float, name: str) -> float:
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError(f"{name} must be in [0, 1], got {value}")
    return value


class LDA(GenerativeClassifier):
    """Gaussian discriminant analysis with one shared covariance: the notes' GDA."""

    def __init__(self, priors=None, shrinkage=None):
        super().__init__(priors=priors)
        if shrinkage is not None:
            _check_unit(shrinkage, "shrinkage")
        self.shrinkage = shrinkage

    def _fit_conditional(self, X: Array, idx: Array) -> None:
        n, p = X.shape
        M = _class_means(X, idx, len(self.classes_))
        R = X - M[idx]  # x_i - mu_{y_i}
        S = R.T @ R / n  # the notes' Sigma (MLE, divided by n)
        if self.shrinkage:
            s = float(self.shrinkage)
            S = (1.0 - s) * S + s * (np.trace(S) / p) * np.eye(p)
        L = _factor(S, "the shared covariance", "shrinkage")
        self.means_ = M
        self.covariance_ = S
        self._chol = L
        self.coef_ = cho_solve(L, M.T).T  # row k: Sigma^{-1} mu_k
        self.intercept_ = -0.5 * np.sum(self.coef_ * M, axis=1) + np.log(self.priors_)

    def _conditional_log_likelihood(self, X: Array) -> Array:
        # log N(x; mu_k, Sigma) = x^T S^-1 mu_k - mu_k^T S^-1 mu_k / 2   (class-specific)
        #                         - x^T S^-1 x / 2 - log|S| / 2 - (p/2) log 2 pi  (shared)
        linear = X @ self.coef_.T - 0.5 * np.sum(self.coef_ * self.means_, axis=1)
        shared = _gaussian_log_density(X, np.zeros(X.shape[1]), self._chol)
        return linear + shared[:, None]

    def decision_function(self, X) -> Array:
        """Linear scores ``X coef_^T + intercept_`` ``(n, K)``; the log-odds ``(n,)`` if K = 2."""
        X = self._prepare(X)
        scores = X @ self.coef_.T + self.intercept_
        return scores[:, 1] - scores[:, 0] if scores.shape[1] == 2 else scores


class QDA(GenerativeClassifier):
    """Gaussian discriminant analysis with one covariance per class."""

    def __init__(self, priors=None, reg_param=0.0):
        super().__init__(priors=priors)
        _check_unit(reg_param, "reg_param")
        self.reg_param = reg_param

    def _fit_conditional(self, X: Array, idx: Array) -> None:
        K, p = len(self.classes_), X.shape[1]
        M = _class_means(X, idx, K)
        r = float(self.reg_param)
        covs = np.empty((K, p, p))
        chols = np.empty((K, p, p))
        for k in range(K):  # a loop over classes, not examples
            R = X[idx == k] - M[k]
            S = R.T @ R / R.shape[0]  # MLE, divided by n_k
            if r:
                S = (1.0 - r) * S + r * np.eye(p)
            covs[k] = S
            chols[k] = _factor(S, f"the covariance of class {self.classes_[k]}", "reg_param")
        self.means_ = M
        self.covariance_ = covs
        self._chol = chols

    def _conditional_log_likelihood(self, X: Array) -> Array:
        return np.column_stack([
            _gaussian_log_density(X, self.means_[k], self._chol[k])
            for k in range(len(self.classes_))
        ])

    def decision_function(self, X) -> Array:
        """Joint log-likelihood ``(n, K)``; the log-odds ``(n,)`` if K = 2. Quadratic in x."""
        jll = self.predict_joint_log_proba(X)
        return jll[:, 1] - jll[:, 0] if jll.shape[1] == 2 else jll
