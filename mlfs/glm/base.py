"""Generalised linear models with a canonical link (notes 3.1, 3.2).

A model file describes only its exponential family
``p(y; eta) = b(y) exp(eta^T T(y) - a(eta))`` as an :class:`ExponentialFamily`.
Everything else follows from the log-partition function ``a``:

    loss  J(Theta) = mean_i [a(eta_i) - T(y_i)^T eta_i] + (alpha/2) ||Theta_slopes||^2
    grad           = A^T (M - T) / n + alpha Theta_slopes,      M = grad a(eta) row by row
    hess           = sum_i (a_i a_i^T) kron Cov_i / n + alpha I_slopes,  Cov_i = hess a(eta_i)

with ``eta = A Theta`` and ``A`` the design matrix (a leading ones column for
the intercept). :func:`nll_objective` packages that as an
:class:`mlfs.core.optim.Objective`, and :class:`GLM` fits it by Newton's
method (which on this loss is IRLS) or gradient descent.

Parameters are a ``(d, m)`` matrix ``Theta`` (intercept row first). The
optimisers work on vectors, so ``Theta`` is passed flattened row-major,
``theta = Theta.ravel()``.

Design: ``design/glm/base.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.optim import GradientDescent, Newton, Objective
from mlfs.core.validation import add_intercept, check_X

Array = np.ndarray


# ------------------------------------------------------------- the family


class ExponentialFamily:
    """An exponential family ``b(y) exp(eta^T T(y) - a(eta))``, described by its functions.

    Abstract: each model file defines one subclass. Every method works on ``n``
    rows at once; ``eta`` and ``mu`` are always ``(n, m)``, even when ``m = 1``.
    """

    n_outputs: int = 1

    def sufficient_stat(self, y) -> Array:
        """``T(y)``, shape ``(n, m)``, for already-encoded targets ``y``."""
        raise NotImplementedError

    def log_partition(self, eta) -> Array:
        """``a(eta)``, shape ``(n,)``, computed stably."""
        raise NotImplementedError

    def mean(self, eta) -> Array:
        """``grad a(eta) = E[T(y)]``, shape ``(n, m)``: the inverse canonical link."""
        raise NotImplementedError

    def covariance(self, eta) -> Array:
        """``hess a(eta) = Cov[T(y)]``, shape ``(n, m, m)``: the IRLS weights."""
        raise NotImplementedError

    def link(self, mu) -> Array:
        """The canonical link ``g(mu) = eta``, the inverse of :meth:`mean`."""
        raise NotImplementedError

    def log_base_measure(self, y) -> Array:
        """``log b(y)``, shape ``(n,)``; constant in ``theta``."""
        raise NotImplementedError


# --------------------------------------------------------- the objective


def _slope_mask(d: int, m: int, fit_intercept: bool) -> Array:
    """``(d, m)`` ones with row 0 zeroed when row 0 is the (unpenalised) intercept."""
    mask = np.ones((d, m))
    if fit_intercept:
        mask[0] = 0.0
    return mask


def nll_objective(family: ExponentialFamily, A, T, alpha: float = 0.0,
                  fit_intercept: bool = True) -> Objective:
    """Penalised mean negative log-likelihood of a canonical-link GLM.

    ``A`` is the ``(n, d)`` design matrix (with its ones column if
    ``fit_intercept``), ``T`` the ``(n, m)`` sufficient statistics. The
    returned :class:`Objective` works on flat ``theta`` of length ``d * m``
    and honours ``idx`` (``None`` = all rows) in every function.
    """
    if alpha < 0:
        raise ValueError(f"alpha must be >= 0, got {alpha}")
    A = np.asarray(A, dtype=float)
    T = np.asarray(T, dtype=float)
    m = family.n_outputs
    if A.ndim != 2 or T.ndim != 2:
        raise ValueError("A and T must be 2-d")
    if A.shape[0] != T.shape[0]:
        raise ValueError(f"A has {A.shape[0]} rows but T has {T.shape[0]}")
    if T.shape[1] != m:
        raise ValueError(f"T must have {m} columns, got {T.shape[1]}")
    n, d = A.shape
    mask = _slope_mask(d, m, fit_intercept)

    def rows(idx):
        return (A, T) if idx is None else (A[idx], T[idx])

    def loss(theta, idx=None):
        Theta = np.asarray(theta, dtype=float).reshape(d, m)
        Ai, Ti = rows(idx)
        eta = Ai @ Theta
        nll = np.mean(family.log_partition(eta) - np.sum(Ti * eta, axis=1))
        return float(nll + 0.5 * alpha * np.sum(mask * Theta ** 2))

    def grad(theta, idx=None):
        Theta = np.asarray(theta, dtype=float).reshape(d, m)
        Ai, Ti = rows(idx)
        M = family.mean(Ai @ Theta)
        G = Ai.T @ (M - Ti) / Ai.shape[0] + alpha * mask * Theta
        return G.ravel()

    def hess(theta, idx=None):
        Theta = np.asarray(theta, dtype=float).reshape(d, m)
        Ai, _ = rows(idx)
        C = family.covariance(Ai @ Theta)  # (n, m, m)
        if m == 1:  # IRLS form A^T W A
            H = (Ai.T * C[:, 0, 0]) @ Ai
        else:
            # H[(j,k),(l,q)] = sum_i A[i,j] A[i,l] C[i,k,q]; row-major theta
            # puts j (feature) outside k (output), so this is (a a^T) kron C.
            H = np.einsum("ij,il,ikq->jklq", Ai, Ai, C).reshape(d * m, d * m)
        H = H / Ai.shape[0]
        H[np.diag_indices_from(H)] += alpha * mask.ravel()
        return H

    return Objective(loss=loss, grad=grad, hess=hess, n_samples=n)


def _lookup_labels(classes: Array, y) -> Array:
    """Indices of ``y`` in the sorted ``classes``; ``ValueError`` on an unseen label."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-d, got shape {y.shape}")
    idx = np.searchsorted(classes, y)
    idx = np.clip(idx, 0, len(classes) - 1)
    unseen = classes[idx] != y
    if np.any(unseen):
        raise ValueError(f"y contains labels not seen in fit: {np.unique(y[unseen])}")
    return idx.astype(int)


# ------------------------------------------------------------- the model


class GLM:
    """A canonical-link GLM fitted by maximum likelihood with an optional L2 penalty.

    Abstract: a subclass supplies ``_targets``, ``_make_family`` and, if its
    parameter layout is not one column, ``_store``.
    """

    _newton_ridge: float = 0.0
    _max_newton_size: int = 2000
    _solvers = ("newton", "gd")

    def __init__(self, solver: str = "newton", alpha: float = 0.0,
                 fit_intercept: bool = True, max_iter: Optional[int] = None,
                 tol: Optional[float] = None, lr: float = 1.0,
                 line_search: bool = True):
        if solver not in self._solvers:
            raise ValueError(f"solver must be one of {self._solvers}, got {solver!r}")
        if alpha < 0:
            raise ValueError(f"alpha must be >= 0, got {alpha}")
        self.solver = solver
        self.alpha = alpha
        self.fit_intercept = fit_intercept
        self.max_iter = max_iter
        self.tol = tol
        self.lr = lr
        self.line_search = line_search

    # ---- subclass hooks

    def _targets(self, y, fitting: bool) -> Array:
        """Validate and encode ``y`` to what the family accepts, ``(n,)``."""
        raise NotImplementedError

    def _make_family(self) -> ExponentialFamily:
        raise NotImplementedError

    def _store(self, Theta: Array) -> None:
        """Default for scalar families: one column, intercept in row 0."""
        if self.fit_intercept:
            self.coef_ = Theta[1:, 0].copy()
            self.intercept_ = float(Theta[0, 0])
        else:
            self.coef_ = Theta[:, 0].copy()
            self.intercept_ = 0.0

    # ---- internals

    def _design(self, X, n_features: Optional[int] = None) -> Array:
        return add_intercept(check_X(X, n_features), self.fit_intercept)

    def _make_optimiser(self, size: int):
        if self.solver == "newton":
            if size > self._max_newton_size:
                raise ValueError(
                    f"solver='newton' needs a {size} x {size} Hessian (d*m = {size} > "
                    f"{self._max_newton_size}); use solver='gd'")
            return Newton(max_iter=50 if self.max_iter is None else self.max_iter,
                          tol=1e-8 if self.tol is None else self.tol,
                          ridge=self._newton_ridge)
        return GradientDescent(lr=self.lr,
                               max_iter=10_000 if self.max_iter is None else self.max_iter,
                               tol=1e-6 if self.tol is None else self.tol,
                               line_search=self.line_search)

    def _initial_theta(self, T: Array, d: int) -> Array:
        """Zeros, with the intercept row at the intercept-only MLE ``link(mean(T))``."""
        Theta = np.zeros((d, self.family.n_outputs))
        if self.fit_intercept:
            Theta[0] = self.family.link(T.mean(axis=0, keepdims=True))[0]
        return Theta

    def _check_fitted(self) -> None:
        if not hasattr(self, "theta_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit first")

    # ---- public interface

    def fit(self, X, y, theta0=None) -> "GLM":
        """Maximum-likelihood fit; ``theta0`` is ``(d, m)`` (or ``(d,)`` when ``m = 1``)."""
        A = self._design(X)
        y_enc = self._targets(y, fitting=True)
        if y_enc.shape[0] != A.shape[0]:
            raise ValueError(f"X has {A.shape[0]} rows but y has {y_enc.shape[0]}")
        self.family = self._make_family()
        m = self.family.n_outputs
        n, d = A.shape
        optimiser = self._make_optimiser(d * m)  # checks the Newton cap first
        T = self.family.sufficient_stat(y_enc)
        objective = nll_objective(self.family, A, T, self.alpha, self.fit_intercept)
        if theta0 is None:
            Theta0 = self._initial_theta(T, d)
        else:
            Theta0 = np.array(theta0, dtype=float)
            if Theta0.shape == (d,) and m == 1:
                Theta0 = Theta0[:, None]
            if Theta0.shape != (d, m):
                raise ValueError(f"theta0 must have shape {(d, m)}, got {Theta0.shape}")
        result = optimiser.minimize(objective, Theta0.ravel())
        self.n_features_in_ = d - 1 if self.fit_intercept else d
        self.theta_ = result.x.reshape(d, m)
        self.loss_history_ = result.loss_history
        self.n_iter_ = result.n_iter
        # optim.Newton stops before max_iter without converging only when no
        # step along a descent direction lowers the loss in float64; on a
        # convex loss that is the optimum to machine precision.
        self.converged_ = bool(result.converged or (
            self.solver == "newton" and result.n_iter < optimiser.max_iter))
        self._store(self.theta_)
        return self

    def _eta(self, X) -> Array:
        self._check_fitted()
        return self._design(X, self.n_features_in_) @ self.theta_

    def decision_function(self, X) -> Array:
        """The linear predictor ``eta = A Theta``: ``(n,)``, or ``(n, K)`` when ``m > 1``."""
        eta = self._eta(X)
        return eta[:, 0] if eta.shape[1] == 1 else eta

    def predict_mean(self, X) -> Array:
        """``E[T(y) | x] = family.mean(eta)``, same shape as :meth:`decision_function`."""
        eta = self._eta(X)  # raises RuntimeError before fit, before self.family exists
        mu = self.family.mean(eta)
        return mu[:, 0] if mu.shape[1] == 1 else mu

    def log_likelihood(self, X, y) -> float:
        """Mean log-likelihood ``mean_i [log b(y_i) + T(y_i)^T eta_i - a(eta_i)]``, no penalty."""
        eta = self._eta(X)
        y_enc = self._targets(y, fitting=False)
        if y_enc.shape[0] != eta.shape[0]:
            raise ValueError(f"X has {eta.shape[0]} rows but y has {y_enc.shape[0]}")
        T = self.family.sufficient_stat(y_enc)
        ll = (self.family.log_base_measure(y_enc) + np.sum(T * eta, axis=1)
              - self.family.log_partition(eta))
        return float(np.mean(ll))
