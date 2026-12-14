"""Mixture of Gaussians fitted by EM (notes 11.1, 11.3, 11.4).

Model: ``z ~ Multinomial(phi)``, ``x | z = j ~ N(mu_j, Sigma_j)`` with full
covariances. EM alternates the E-step ``w_ij = p(z_i = j | x_i; theta)``
(in log space, normalised by log-sum-exp) and the M-step (GDA's estimates with
the indicators replaced by ``w``), plus a covariance floor ``reg_covar * I``.
The log-likelihood never decreases (11.13); ``elbo`` exposes the bound behind
that argument.

Design: ``design/mixture/gmm.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from mlfs.core.kernels import squared_distances
from mlfs.core.numerics import cholesky, logsumexp, solve_triangular
from mlfs.core.validation import check_X
from mlfs.mixture.base import INITS, init_centroids

Array = np.ndarray

_LOG_2PI = np.log(2.0 * np.pi)


@dataclass(frozen=True)
class EMResult:
    """One run of EM from one start."""

    weights: Array  # (k,) phi
    means: Array  # (k, p) mu
    covariances: Array  # (k, p, p) Sigma
    resp: Array  # (n, k) posterior w at the final parameters
    log_likelihood: float  # l / n at the final parameters
    history: Array  # (n_iter + 1,), l / n after 0, 1, ... M-steps
    weights_path: Array  # (n_iter + 1, k), the parameters each history entry is measured at
    means_path: Array  # (n_iter + 1, k, p)
    covariances_path: Array  # (n_iter + 1, k, p, p)
    n_iter: int
    converged: bool


# ---------------------------------------------------------------- the two steps


def log_gaussian(X, means, covariances) -> Array:
    """``log N(x_i; mu_j, Sigma_j)`` for every row and component, shape ``(n, k)``.

    With ``Sigma = L L^T``: ``-1/2 ||L^{-1}(x - mu)||^2 - sum log diag L - (p/2) log 2 pi``.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape
    out = np.empty((n, len(means)))
    for j, (mu, cov) in enumerate(zip(means, covariances)):
        try:
            L = cholesky(cov)
        except np.linalg.LinAlgError:
            raise ValueError(f"covariance {j} is not positive definite; "
                             "increase reg_covar") from None
        Z = solve_triangular(L, (X - mu).T, lower=True)  # (p, n), L^{-1}(x - mu)
        out[:, j] = (-0.5 * np.einsum("ij,ij->j", Z, Z) - np.sum(np.log(np.diag(L)))
                     - 0.5 * p * _LOG_2PI)
    return out


def e_step(X, weights, means, covariances) -> tuple[Array, float]:
    """Log responsibilities ``log w`` ``(n, k)`` and the mean log-likelihood ``l / n``."""
    with np.errstate(divide="ignore"):  # a weight of exactly 0 gives log 0 = -inf
        log_rho = np.log(weights) + log_gaussian(X, means, covariances)
    log_px = logsumexp(log_rho, axis=1, keepdims=True)  # log p(x_i; theta)
    return log_rho - log_px, float(np.mean(log_px))


def m_step(X, resp, reg_covar: float = 1e-6) -> tuple[Array, Array, Array]:
    """The notes' M-step from responsibilities ``(n, k)``, plus ``reg_covar * I``."""
    X = np.asarray(X, dtype=float)
    resp = np.asarray(resp, dtype=float)
    n, p = X.shape
    nk = resp.sum(axis=0) + 10 * np.finfo(float).eps  # sum_i w_ij, never 0
    weights = nk / n
    means = resp.T @ X / nk[:, None]
    covariances = np.empty((len(nk), p, p))
    for j in range(len(nk)):
        D = X - means[j]
        covariances[j] = (resp[:, j] * D.T) @ D / nk[j]
        covariances[j].flat[::p + 1] += reg_covar
    return weights, means, covariances


def elbo(X, resp, weights, means, covariances) -> float:
    """``(1/n) sum_i sum_j w_ij log(p(x_i, z_i = j; theta) / w_ij)``, at most ``l / n``."""
    resp = np.asarray(resp, dtype=float)
    with np.errstate(divide="ignore"):
        log_joint = np.log(weights) + log_gaussian(X, means, covariances)
        log_resp = np.log(resp)
    pos = resp > 0  # 0 log(.../0) = 0
    return float(np.sum(resp[pos] * (log_joint[pos] - log_resp[pos])) / resp.shape[0])


# ------------------------------------------------------------------- the loop


def _check_params(weights, means, covariances, k: int, p: int):
    weights = np.array(weights, dtype=float)
    means = np.array(means, dtype=float)
    covariances = np.array(covariances, dtype=float)
    if weights.shape != (k,) or means.shape != (k, p) or covariances.shape != (k, p, p):
        raise ValueError(f"init must be (weights ({k},), means ({k}, {p}), covariances "
                         f"({k}, {p}, {p})), got {weights.shape}, {means.shape}, "
                         f"{covariances.shape}")
    if not (np.all(np.isfinite(weights)) and np.all(np.isfinite(means))
            and np.all(np.isfinite(covariances))):
        raise ValueError("init contains NaN or inf")
    if np.any(weights < 0) or not np.isclose(weights.sum(), 1.0):
        raise ValueError("init weights must be non-negative and sum to 1")
    for j, cov in enumerate(covariances):
        if not np.allclose(cov, cov.T):
            raise ValueError(f"init covariance {j} is not symmetric")
        try:
            cholesky(cov)
        except np.linalg.LinAlgError:
            raise ValueError(f"init covariance {j} is not positive definite") from None
    return weights, means, covariances


def init_params(X, n_components: int, init="k-means++", rng=None,
                reg_covar: float = 1e-6) -> tuple[Array, Array, Array]:
    """The starting ``(weights, means, covariances)`` for EM."""
    X = check_X(X)
    n, p = X.shape
    if not 1 <= n_components <= n:
        raise ValueError(f"n_components must be in 1..{n} (the number of rows), "
                         f"got {n_components}")
    if isinstance(init, str):
        centres = init_centroids(X, n_components, init, rng)  # validates the name
        nearest = np.argmin(squared_distances(X, centres), axis=1)
        resp = np.zeros((n, n_components))
        resp[np.arange(n), nearest] = 1.0  # hard w, as in k-means
        return m_step(X, resp, reg_covar)
    if not isinstance(init, (tuple, list)) or len(init) != 3:
        raise ValueError(f"init must be one of {INITS} or a tuple "
                         f"(weights, means, covariances), got {type(init).__name__}")
    return _check_params(*init, n_components, p)


def em(X, weights, means, covariances, max_iter: int = 100, tol: float = 1e-3,
       reg_covar: float = 1e-6) -> EMResult:
    """EM from ``theta_0`` (not modified) until ``l / n`` changes by less than ``tol``."""
    X = np.asarray(X, dtype=float)
    weights = np.array(weights, dtype=float)
    means = np.array(means, dtype=float)
    covariances = np.array(covariances, dtype=float)
    log_resp, ll = e_step(X, weights, means, covariances)
    history, w_path, m_path, c_path = [ll], [weights], [means], [covariances]
    converged = False
    for _ in range(max_iter):
        weights, means, covariances = m_step(X, np.exp(log_resp), reg_covar)
        log_resp, ll = e_step(X, weights, means, covariances)
        history.append(ll)
        w_path.append(weights)
        m_path.append(means)
        c_path.append(covariances)
        if abs(history[-1] - history[-2]) < tol:
            converged = True
            break
    return EMResult(weights, means, covariances, np.exp(log_resp), ll, np.array(history),
                    np.stack(w_path), np.stack(m_path), np.stack(c_path),
                    len(history) - 1, converged)


class GaussianMixture:
    """A mixture of full-covariance Gaussians fitted by EM, with ``n_init`` restarts."""

    def __init__(self, n_components: int = 1, init="k-means++", n_init: int = 1,
                 max_iter: int = 100, tol: float = 1e-3, reg_covar: float = 1e-6,
                 seed: Optional[int] = None):
        if n_components < 1:
            raise ValueError(f"n_components must be >= 1, got {n_components}")
        if n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {n_init}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        if reg_covar < 0:
            raise ValueError(f"reg_covar must be >= 0, got {reg_covar}")
        if isinstance(init, str) and init not in INITS:
            raise ValueError(f"init must be one of {INITS} or a tuple, got {init!r}")
        self.n_components = n_components
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.reg_covar = reg_covar
        self.seed = seed

    def fit(self, X) -> "GaussianMixture":
        """Run EM from ``n_init`` starts and keep the highest log-likelihood; returns ``self``."""
        X = check_X(X)
        rng = np.random.default_rng(self.seed)
        n_runs = self.n_init if isinstance(self.init, str) else 1
        best, lls = None, []
        for _ in range(n_runs):
            start = init_params(X, self.n_components, self.init, rng, self.reg_covar)
            run = em(X, *start, max_iter=self.max_iter, tol=self.tol, reg_covar=self.reg_covar)
            lls.append(run.log_likelihood)
            if best is None or run.log_likelihood > best.log_likelihood:
                best = run
        self.weights_ = best.weights
        self.means_ = best.means
        self.covariances_ = best.covariances
        self.log_likelihood_history_ = best.history
        self.lower_bound_ = best.log_likelihood
        self.n_iter_ = best.n_iter
        self.converged_ = best.converged
        self.run_log_likelihoods_ = np.array(lls)
        self.n_features_in_ = X.shape[1]
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "weights_"):
            raise RuntimeError("GaussianMixture is not fitted; call fit first")

    def _e_step(self, X):
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        with np.errstate(divide="ignore"):
            log_rho = np.log(self.weights_) + log_gaussian(X, self.means_, self.covariances_)
        return log_rho, logsumexp(log_rho, axis=1)

    def predict_proba(self, X) -> Array:
        """Responsibilities ``p(z = j | x)``, shape ``(m, k)``."""
        log_rho, log_px = self._e_step(X)
        return np.exp(log_rho - log_px[:, None])

    def predict(self, X) -> Array:
        """The most probable component for each row, shape ``(m,)``."""
        return np.argmax(self._e_step(X)[0], axis=1)

    def fit_predict(self, X) -> Array:
        """``fit(X)``, then ``predict(X)``."""
        return self.fit(X).predict(X)

    def score_samples(self, X) -> Array:
        """``log p(x; theta)`` for each row, shape ``(m,)``."""
        return self._e_step(X)[1]

    def score(self, X) -> float:
        """Mean log-likelihood ``l / m`` of ``X``."""
        return float(np.mean(self.score_samples(X)))
