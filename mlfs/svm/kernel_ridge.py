"""Kernel ridge regression: the notes' LMS with the kernel trick (5.3), plus a ridge.

The model ``theta^T phi(x)`` is stored as ``beta``, with
``theta = sum_i beta_i phi(x_i)`` (5.6), and predicts
``sum_i beta_i K(x_i, x)`` (5.12). It minimises

    J(theta) = 1/2 sum_i (y_i - theta^T phi(x_i))^2 + (lambda/2) ||theta||^2
             = 1/2 ||y - K beta||^2 + (lambda/2) beta^T K beta

either in closed form, ``(K + lambda I) beta = y``, or by the notes' kernelised
LMS update ``beta <- beta + alpha (y - K beta - lambda beta)`` (5.11 with a ridge).

Design: ``design/svm/kernel_ridge.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.metrics import r2_score
from mlfs.core.numerics import cholesky_solve
from mlfs.core.optim import GradientDescent, Objective
from mlfs.core.validation import check_X, check_Xy
from mlfs.svm.base import kernel_function

Array = np.ndarray

SOLVERS = ("cholesky", "lms")


def lms_objective(K, y, alpha: float = 0.0) -> Objective:
    """The kernelised LMS problem as an ``optim.Objective`` over ``beta``.

    ``loss(beta)`` is ``J(theta) / n`` at ``theta = sum_i beta_i phi(x_i)``;
    ``grad(beta)`` is ``((K + alpha I) beta - y) / n``, the beta-coordinates of
    ``grad_theta J / n`` (not the gradient in beta, which is K times it), so a
    gradient-descent step on it is the notes' update (5.11) with a ridge.
    """
    K = np.asarray(K, dtype=float)
    y = np.asarray(y, dtype=float)
    n, lam = len(y), float(alpha)

    def loss(beta, idx=None):
        Kb = K @ beta
        r = y - Kb
        return (0.5 * float(r @ r) + 0.5 * lam * float(beta @ Kb)) / n

    def grad(beta, idx=None):
        return (K @ beta + lam * beta - y) / n

    return Objective(loss, grad, n_samples=n)


class KernelRidge:
    """Ridge regression in a kernel's feature space, one coefficient per example."""

    def __init__(self, alpha: float = 1.0, kernel="rbf", gamma: Optional[float] = None,
                 degree: int = 3, coef0: float = 1.0, solver: str = "cholesky",
                 lr: Optional[float] = None, max_iter: int = 10_000, tol: float = 1e-8):
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        kernel_function(kernel, gamma, degree, coef0)  # fail early on a bad name
        self.alpha = alpha
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.solver = solver
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol

    def _kernel(self):
        return kernel_function(self.kernel, self.gamma, self.degree, self.coef0)

    # -------------------------------------------------------------- fit

    def _solve_cholesky(self, K: Array, y: Array) -> Array:
        try:
            return cholesky_solve(K, y, jitter=float(self.alpha))  # (K + lambda I) beta = y
        except np.linalg.LinAlgError:
            raise ValueError("K + alpha*I is not positive definite (a singular Gram "
                             "matrix with alpha = 0); use alpha > 0 or "
                             "solver='lms'") from None

    def _solve_lms(self, K: Array, y: Array):
        n, lam = len(y), float(self.alpha)
        lr = self.lr
        if lr is None:
            L = float(np.linalg.eigvalsh(K)[-1]) + lam  # smoothness of J in theta
            lr = n / L  # the notes' alpha = lr / n = 1 / L
        optimiser = GradientDescent(lr=lr, max_iter=self.max_iter, tol=self.tol)
        return optimiser.minimize(lms_objective(K, y, lam), np.zeros(n))

    def fit(self, X, y) -> "KernelRidge":
        """Solve for ``beta`` (``dual_coef_``); returns ``self``."""
        X, y = check_Xy(X, y)
        K = self._kernel()(X)
        if self.solver == "cholesky":
            beta = self._solve_cholesky(K, y)
        else:
            result = self._solve_lms(K, y)
            beta = result.x
            self.loss_history_ = result.loss_history
            self.n_iter_ = result.n_iter
            self.converged_ = result.converged
        self.dual_coef_ = beta
        self.X_fit_ = X
        self.n_features_in_ = X.shape[1]
        return self

    # ------------------------------------------------------- prediction

    def _check_fitted(self) -> None:
        if not hasattr(self, "dual_coef_"):
            raise RuntimeError("KernelRidge is not fitted; call fit first")

    def predict(self, X) -> Array:
        """``sum_i beta_i K(x_i, x)`` for each row of ``X`` (notes 5.12), shape ``(m,)``."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        return self._kernel()(X, self.X_fit_) @ self.dual_coef_

    def score(self, X, y) -> float:
        """R-squared of :meth:`predict` on ``(X, y)``."""
        X, y = check_Xy(X, y)
        return r2_score(y, self.predict(X))
