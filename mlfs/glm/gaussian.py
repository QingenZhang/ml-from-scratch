"""Least squares as a GLM: the unit-variance Gaussian family with the identity link (notes 3.2.1).

The base class's loss becomes ``mean 1/2 (y - theta^T x)^2``, the notes'
least-squares cost over ``n``, and Newton (IRLS with unit weights) solves the
normal equations in one step. ``mlfs.linear.LinearRegression`` stays the
least-squares model; this file shows the equivalence and imports nothing
from ``mlfs.linear``.

Design: ``design/glm/gaussian.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.metrics import r2_score
from mlfs.glm.base import GLM, ExponentialFamily

Array = np.ndarray

_HALF_LOG_2PI = 0.5 * np.log(2.0 * np.pi)


class Gaussian(ExponentialFamily):
    """N(mu, 1) with ``eta = mu``, ``T(y) = y``, ``a(eta) = eta^2 / 2``."""

    n_outputs = 1

    def sufficient_stat(self, y) -> Array:
        return np.asarray(y, dtype=float)[:, None]

    def log_partition(self, eta) -> Array:
        return 0.5 * np.asarray(eta, dtype=float)[:, 0] ** 2

    def mean(self, eta) -> Array:
        return np.array(eta, dtype=float)  # identity response, as a copy

    def covariance(self, eta) -> Array:
        return np.ones((np.asarray(eta).shape[0], 1, 1))

    def link(self, mu) -> Array:
        return np.array(mu, dtype=float)  # identity link; defined for every real mu

    def log_base_measure(self, y) -> Array:
        y = np.asarray(y, dtype=float)
        return -0.5 * y ** 2 - _HALF_LOG_2PI


class GaussianRegression(GLM):
    """Least-squares linear regression fitted as a GLM (Newton takes one step)."""

    def _targets(self, y, fitting: bool) -> Array:
        y = np.array(y, dtype=float)
        if y.ndim != 1:
            raise ValueError(f"y must be 1-d, got shape {y.shape}")
        if not np.all(np.isfinite(y)):
            raise ValueError("y contains NaN or inf")
        return y

    def _make_family(self) -> Gaussian:
        return Gaussian()

    def predict(self, X) -> Array:
        """``theta^T x``, shape ``(n,)``."""
        return self.predict_mean(X)

    def score(self, X, y) -> float:
        """R^2 of :meth:`predict`."""
        return r2_score(self._targets(y, fitting=False), self.predict(X))
