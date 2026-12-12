"""Least squares by the LMS rule: batch and stochastic gradient descent.

The loss ``J(theta) = 1/2 mean((X theta - y)^2)`` is described once as an
:class:`mlfs.core.optim.Objective`; :class:`LMSRegressor` hands it to
``optim.GradientDescent`` (batch) or ``optim.SGD`` (stochastic). With
``batch_size=1`` and no momentum, each SGD step is the notes' LMS update
``theta <- theta + lr * (y_i - theta^T x_i) x_i``.

Design: ``design/linear/lms.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.optim import SGD, GradientDescent, Objective
from mlfs.linear.ols import LinearModel, _check_Xy

Array = np.ndarray

SOLVERS = ("batch", "stochastic")


def squared_loss_objective(X, y) -> Objective:
    """``1/2 mean((X theta - y)^2)`` with its gradient and Hessian, per ``optim``'s contract.

    ``X`` is the design as the optimiser should see it (include a column of
    ones for an intercept). Every function slices by ``idx`` so SGD sees
    real minibatches.
    """
    X, y = _check_Xy(X, y)

    def rows(idx):
        return (X, y) if idx is None else (X[idx], y[idx])

    def loss(theta, idx=None):
        Xb, yb = rows(idx)
        r = Xb @ theta - yb
        return 0.5 * float(r @ r) / len(yb)

    def grad(theta, idx=None):
        Xb, yb = rows(idx)
        return Xb.T @ (Xb @ theta - yb) / len(yb)

    def hess(theta, idx=None):
        Xb, _ = rows(idx)
        return Xb.T @ Xb / Xb.shape[0]

    return Objective(loss, grad, hess, n_samples=X.shape[0])


def _design(X, fit_intercept: bool) -> Array:
    """``X`` with a leading column of ones (the notes' ``x_0 = 1``), or a float copy."""
    X = np.array(X, dtype=float)
    if not fit_intercept:
        return X
    return np.column_stack([np.ones(X.shape[0]), X])


class LMSRegressor(LinearModel):
    """Linear regression fitted by batch (``"batch"``) or stochastic
    (``"stochastic"``) gradient descent on the averaged squared loss.

    Because the loss is an average, the notes' batch step size ``alpha``
    equals ``lr / n``; the stochastic step with ``batch_size=1`` uses
    ``alpha = lr`` directly.
    """

    def __init__(self, solver: str = "batch", lr: float = 0.1,
                 fit_intercept: bool = True,
                 max_iter: int = 1000, tol: float = 1e-8, line_search: bool = False,
                 batch_size: int = 1, n_epochs: int = 50, momentum: float = 0.0,
                 shuffle: bool = True, seed: Optional[int] = 0):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        self.solver = solver
        self.lr = lr
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.line_search = line_search
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.momentum = momentum
        self.shuffle = shuffle
        self.seed = seed

    def _make_optimiser(self):
        if self.solver == "batch":
            return GradientDescent(lr=self.lr, max_iter=self.max_iter, tol=self.tol,
                                   line_search=self.line_search)
        return SGD(lr=self.lr, momentum=self.momentum, batch_size=self.batch_size,
                   n_epochs=self.n_epochs, shuffle=self.shuffle, seed=self.seed)

    def fit(self, X, y, theta0=None) -> "LMSRegressor":
        X, y = _check_Xy(X, y)
        A = _design(X, self.fit_intercept)
        d = A.shape[1]
        if theta0 is None:
            theta0 = np.zeros(d)
        else:
            theta0 = np.asarray(theta0, dtype=float)
            if theta0.shape != (d,):
                raise ValueError(f"theta0 must have shape ({d},), got {theta0.shape}")
        res = self._make_optimiser().minimize(squared_loss_objective(A, y), theta0)
        theta = res.x
        if self.fit_intercept:
            self.intercept_, self.coef_ = float(theta[0]), theta[1:]
        else:
            self.intercept_, self.coef_ = 0.0, theta
        self.loss_history_ = res.loss_history
        self.n_iter_ = res.n_iter
        self.converged_ = res.converged
        return self
