"""Independent components analysis by maximum likelihood (notes ch. 13).

Model: ``x = A s`` with independent sources, each with the logistic density
``p_s(s) = g'(s)`` (g the sigmoid). With ``W = A^{-1}`` the log likelihood is

    l(W) = sum_i ( sum_j log g'(w_j^T x_i) + log |W| ),

and Bell and Sejnowski's stochastic gradient ascent rule for one example is

    W := W + alpha ( (1 - 2 g(W x_i)) x_i^T + (W^T)^{-1} ).

The data are centred (the notes assume zero mean) and, by default, whitened
first; the rule then runs on the whitened data and the overall unmixing
matrix is ``W K``. Sources come back up to permutation, scale and sign.

Design: ``design/decomp/ica.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from mlfs.core.numerics import log_sigmoid, sigmoid
from mlfs.core.validation import check_X
from mlfs.decomp.base import standardize, whitening_matrix

Array = np.ndarray

_WINDOW = 5  # epochs averaged by the stopping rule, to see through the noise of SGA


@dataclass(frozen=True)
class SGAResult:
    """One run of the notes' stochastic gradient ascent."""

    W: Array  # (d, d), the unmixing matrix at the end
    history: Array  # (n_iter + 1,), l(W)/n at the start and after each epoch
    W_path: Array  # (n_iter + 1, d, d), W at the start and after each epoch
    n_iter: int
    converged: bool


def log_density(s) -> Array:
    """``log g'(s) = log g(s) + log g(-s)``, the log of the logistic density, without overflow."""
    s = np.asarray(s, dtype=float)
    return log_sigmoid(s) + log_sigmoid(-s)


def log_likelihood(W, X) -> float:
    """The notes' log likelihood divided by n: ``mean_i sum_j log g'(w_j^T x_i) + log |det W|``."""
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    sign, logdet = np.linalg.slogdet(W)
    if sign == 0:
        return -np.inf
    return float(log_density(X @ W.T).sum() / X.shape[0] + logdet)


def log_likelihood_grad(W, X) -> Array:
    """Gradient of ``log_likelihood``: ``(1/n) sum_i (1 - 2 g(W x_i)) x_i^T + (W^T)^{-1}``."""
    W = np.asarray(W, dtype=float)
    X = np.asarray(X, dtype=float)
    return (1.0 - 2.0 * sigmoid(X @ W.T)).T @ X / X.shape[0] + np.linalg.inv(W).T


def sga(X, W, lr: float = 0.01, max_iter: int = 200, batch_size: int = 1, tol: float = 1e-4,
        rng=None) -> SGAResult:
    """Run the notes' update rule in epochs over shuffled rows, from ``W`` (not modified).

    ``batch_size = 1`` is the notes' per-example rule; a larger batch averages its
    first term over the batch. Stops when the mean of ``l(W)/n`` over the last 5
    epochs differs from the mean over the 5 before by at most ``tol``, or after
    ``max_iter`` epochs.
    """
    X = np.asarray(X, dtype=float)
    W = np.array(W, dtype=float)
    rng = np.random.default_rng(rng)
    n = X.shape[0]
    history = [log_likelihood(W, X)]
    path = [W.copy()]
    converged = False
    for _ in range(max_iter):
        order = rng.permutation(n)
        for start in range(0, n, batch_size):
            xb = X[order[start:start + batch_size]]
            W += lr * ((1.0 - 2.0 * sigmoid(xb @ W.T)).T @ xb / len(xb) + np.linalg.inv(W).T)
        history.append(log_likelihood(W, X))
        path.append(W.copy())
        if len(history) > 2 * _WINDOW:  # compare mean l over the last two windows of epochs
            recent = np.mean(history[-_WINDOW:])
            before = np.mean(history[-2 * _WINDOW:-_WINDOW])
            if abs(recent - before) <= tol:
                converged = True
                break
    return SGAResult(W, np.array(history), np.stack(path), len(history) - 1, converged)


def amari_distance(P) -> float:
    """Amari index in [0, 1]; 0 exactly when ``P`` is a permutation times a diagonal matrix."""
    P = np.abs(np.asarray(P, dtype=float))
    d = P.shape[0]
    if P.shape != (d, d) or d < 2:
        raise ValueError(f"P must be square with d >= 2, got shape {P.shape}")
    rows = (P / P.max(axis=1, keepdims=True)).sum(axis=1) - 1.0
    cols = (P / P.max(axis=0, keepdims=True)).sum(axis=0) - 1.0
    return float((rows.sum() + cols.sum()) / (2.0 * d * (d - 1)))


def _random_orthogonal(d: int, rng: np.random.Generator) -> Array:
    """Q from the QR of a Gaussian matrix, column signs fixed so Q is uniformly distributed."""
    Q, R = np.linalg.qr(rng.normal(size=(d, d)))
    return Q * np.sign(np.diag(R))


class ICA:
    """Independent components analysis by the notes' maximum-likelihood rule (sigmoid CDF)."""

    def __init__(self, whiten: bool = True, lr: float = 0.01, max_iter: int = 200,
                 batch_size: int = 1, tol: float = 1e-4, w_init=None,
                 seed: Optional[int] = None):
        if lr <= 0:
            raise ValueError(f"lr must be > 0, got {lr}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        self.whiten = whiten
        self.lr = lr
        self.max_iter = max_iter
        self.batch_size = batch_size
        self.tol = tol
        self.w_init = w_init
        self.seed = seed

    def fit(self, X) -> "ICA":
        """Centre (and whiten) ``X``, run stochastic gradient ascent on l(W); returns ``self``."""
        X = check_X(X)
        n, d = X.shape
        if self.batch_size > n:
            raise ValueError(f"batch_size={self.batch_size} exceeds n = {n}")
        rng = np.random.default_rng(self.seed)
        self.mean_, _ = standardize(X)
        Xc = X - self.mean_
        K = whitening_matrix(Xc) if self.whiten else np.eye(d)
        if self.w_init is None:
            W0 = _random_orthogonal(d, rng)
        else:
            W0 = np.array(self.w_init, dtype=float)
            if W0.shape != (d, d):
                raise ValueError(f"w_init must have shape ({d}, {d}), got {W0.shape}")
        run = sga(Xc @ K.T, W0, self.lr, self.max_iter, self.batch_size, self.tol, rng)
        self.whitening_ = K
        self.unmixing_ = run.W
        self.components_ = run.W @ K
        self.mixing_ = np.linalg.inv(self.components_)
        # l_x(W K)/n = l_z(W)/n + log|det K|
        self.log_likelihood_history_ = run.history + np.linalg.slogdet(K)[1]
        self.n_iter_ = run.n_iter
        self.converged_ = run.converged
        self.n_features_in_ = d
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("ICA is not fitted; call fit first")

    def transform(self, X) -> Array:
        """Recovered sources ``s_i = W (x_i - mu)``, shape ``(m, d)``."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        return (X - self.mean_) @ self.components_.T

    def fit_transform(self, X) -> Array:
        """``fit(X).transform(X)``."""
        return self.fit(X).transform(X)

    def inverse_transform(self, S) -> Array:
        """Back to the mixtures: ``x_i = A s_i + mu``, shape ``(m, d)``."""
        self._check_fitted()
        S = check_X(S, n_features=self.n_features_in_)
        return S @ self.mixing_.T + self.mean_

    def score(self, X) -> float:
        """Average log likelihood ``l(W)/m`` of ``X`` under the fitted model."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        return log_likelihood(self.components_, X - self.mean_)
