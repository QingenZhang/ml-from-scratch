"""Poisson regression as a GLM with the Poisson family (notes 3.1, 3.2).

``log lambda = theta^T x``. The response ``exp(eta)`` is unbounded, so the loss
has no global smoothness constant: GD keeps its line search on by default.

Design: ``design/glm/poisson.md``.
"""

from __future__ import annotations

import math

import numpy as np

from mlfs.glm.base import GLM, ExponentialFamily

Array = np.ndarray

_lgamma = np.vectorize(math.lgamma, otypes=[float])


class Poisson(ExponentialFamily):
    """Poisson(lambda) with ``eta = log lambda``, ``T(y) = y``, ``a(eta) = e^eta``, ``b(y) = 1/y!``."""

    n_outputs = 1

    def sufficient_stat(self, y) -> Array:
        return np.asarray(y, dtype=float)[:, None]

    def log_partition(self, eta) -> Array:
        with np.errstate(over="ignore"):  # inf is rejected by the line search
            return np.exp(np.asarray(eta, dtype=float)[:, 0])

    def mean(self, eta) -> Array:
        with np.errstate(over="ignore"):
            return np.exp(np.asarray(eta, dtype=float))

    def covariance(self, eta) -> Array:
        return self.mean(eta)[:, :, None]

    def link(self, mu) -> Array:
        mu = np.asarray(mu, dtype=float)
        if np.any(mu <= 0):
            raise ValueError("the Poisson link needs mu > 0 (are all targets zero?)")
        return np.log(mu)

    def log_base_measure(self, y) -> Array:
        return -_lgamma(np.asarray(y, dtype=float) + 1.0)


def mean_poisson_deviance(y, mu) -> float:
    """``2 mean(y log(y/mu) - y + mu)``, with ``y log(y/mu) = 0`` where ``y = 0``."""
    y = np.asarray(y, dtype=float)
    mu = np.asarray(mu, dtype=float)
    if y.ndim != 1 or y.shape != mu.shape:
        raise ValueError(f"y and mu must be 1-d of the same length, got {y.shape}, {mu.shape}")
    if np.any(y < 0):
        raise ValueError("y must be non-negative")
    if np.any(mu <= 0):
        raise ValueError("mu must be positive")
    pos = y > 0
    ylog = np.zeros_like(y)
    ylog[pos] = y[pos] * np.log(y[pos] / mu[pos])
    return float(2.0 * np.mean(ylog - y + mu))


class PoissonRegression(GLM):
    """Poisson regression for counts (or any non-negative targets)."""

    def _targets(self, y, fitting: bool) -> Array:
        y = np.array(y, dtype=float)
        if y.ndim != 1:
            raise ValueError(f"y must be 1-d, got shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or inf")
        if np.any(y < 0):
            raise ValueError("Poisson targets must be non-negative")
        return y

    def _make_family(self) -> Poisson:
        return Poisson()

    def predict(self, X) -> Array:
        """Expected counts ``lambda = exp(theta^T x)``, ``(n,)``."""
        return self.predict_mean(X)

    def score(self, X, y) -> float:
        """``D^2 = 1 - D(y, lambda_hat) / D(y, ybar)``: fraction of deviance explained."""
        y = self._targets(y, fitting=False)
        mu = self.predict(X)
        null = mean_poisson_deviance(y, np.full_like(y, y.mean()))
        return 1.0 - mean_poisson_deviance(y, mu) / null
