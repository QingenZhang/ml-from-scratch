"""The lasso by cyclic coordinate descent with soft-thresholding.

Objective (scikit-learn's convention, intercept unpenalised):

    (1 / 2n) ||y - X b - b0||^2 + alpha ||b||_1

The L1 norm has no gradient at zero, so ``optim`` does not apply. Minimising
over one coordinate at a time has a closed form, the soft-thresholding
operator, which sets coefficients exactly to zero.

Design: ``design/linear/lasso.md``.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from mlfs.linear.base import LinearModel, center_data

Array = np.ndarray


def soft_threshold(z, t: float):
    """``sign(z) * max(|z| - t, 0)``: the minimiser of ``1/2 (b - z)^2 + t |b|``."""
    if t < 0:
        raise ValueError(f"t must be >= 0, got {t}")
    z = np.asarray(z, dtype=float)
    out = np.sign(z) * np.maximum(np.abs(z) - t, 0.0)
    return float(out) if out.ndim == 0 else out


def alpha_max(X, y, fit_intercept: bool = True) -> float:
    """Smallest ``alpha`` whose lasso solution is all zeros: ``max_j |X_j^T y| / n``."""
    Xc, yc, _, _ = center_data(X, y, fit_intercept)
    return float(np.max(np.abs(Xc.T @ yc)) / Xc.shape[0]) if Xc.shape[1] else 0.0


def _objective(X: Array, y: Array, beta: Array, alpha: float) -> float:
    r = y - X @ beta
    return float(r @ r) / (2 * X.shape[0]) + alpha * float(np.abs(beta).sum())


def _coordinate_descent(X: Array, y: Array, alpha: float, beta: Array,
                        max_iter: int, tol: float):
    """Cyclic coordinate descent on centred data.

    Returns ``(beta, n_iter, objective_history, converged)``.
    """
    n, p = X.shape
    z = np.sum(X**2, axis=0) / n           # z_j = ||X_j||^2 / n
    r = y - X @ beta                       # residual, kept up to date
    history = [_objective(X, y, beta, alpha)]
    for it in range(1, max_iter + 1):
        max_change = 0.0
        for j in range(p):
            if z[j] == 0.0:                # constant column: stays at zero
                continue
            old = beta[j]
            rho = X[:, j] @ r / n + z[j] * old
            new = soft_threshold(rho, alpha) / z[j]
            if new != old:
                r -= X[:, j] * (new - old)
                beta[j] = new
                max_change = max(max_change, abs(new - old))
        history.append(_objective(X, y, beta, alpha))
        if max_change <= tol:
            return beta, it, np.array(history), True
    return beta, max_iter, np.array(history), False


class Lasso(LinearModel):
    """L1-penalised least squares, ``(1/2n)||y - Xb - b0||^2 + alpha ||b||_1``."""

    def __init__(self, alpha: float = 1.0, fit_intercept: bool = True,
                 max_iter: int = 1000, tol: float = 1e-4):
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol

    def fit(self, X, y, coef_init: Optional[Array] = None) -> "Lasso":
        Xc, yc, x_mean, y_mean = center_data(X, y, self.fit_intercept)
        p = Xc.shape[1]
        if coef_init is None:
            beta = np.zeros(p)
        else:
            beta = np.array(coef_init, dtype=float)   # copy: never modify the caller's
            if beta.shape != (p,):
                raise ValueError(f"coef_init must have shape ({p},), got {beta.shape}")
        beta, n_iter, history, converged = _coordinate_descent(
            Xc, yc, float(self.alpha), beta, self.max_iter, self.tol)
        if not converged:
            warnings.warn(
                f"Lasso did not converge in {self.max_iter} sweeps "
                f"(alpha={self.alpha}); increase max_iter or tol",
                RuntimeWarning, stacklevel=2)
        self.coef_ = beta
        self.intercept_ = float(y_mean - x_mean @ beta)
        self.n_iter_ = n_iter
        self.loss_history_ = history
        self.converged_ = converged
        return self


def lasso_path(X, y, alphas=None, n_alphas: int = 100, eps: float = 1e-3,
               fit_intercept: bool = True, max_iter: int = 1000, tol: float = 1e-4):
    """Lasso solutions over a decreasing grid of penalties, each warm-started.

    Returns ``(alphas, coefs, intercepts)`` with ``coefs`` of shape ``(k, p)``.
    """
    if alphas is None:
        if not 0 < eps <= 1:
            raise ValueError(f"eps must be in (0, 1], got {eps}")
        a_max = alpha_max(X, y, fit_intercept)
        alphas = np.geomspace(a_max, eps * a_max, n_alphas) if a_max > 0 \
            else np.zeros(n_alphas)
    alphas = np.sort(np.asarray(alphas, dtype=float))[::-1]
    if alphas.size and alphas[-1] < 0:
        raise ValueError("alphas must be >= 0")
    coefs, intercepts = [], []
    coef = None
    for a in alphas:
        model = Lasso(a, fit_intercept, max_iter, tol).fit(X, y, coef_init=coef)
        coef = model.coef_
        coefs.append(coef.copy())
        intercepts.append(model.intercept_)
    p = np.asarray(X).shape[1]
    return alphas, np.array(coefs).reshape(len(alphas), p), np.array(intercepts)
