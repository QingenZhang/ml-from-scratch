"""Kernel (Gram) matrices: linear, polynomial and RBF.

Each kernel takes ``X`` of shape ``(n, d)`` and optional ``Y`` of shape
``(m, d)`` and returns ``K`` of shape ``(n, m)`` with ``K[i, j] = k(x_i, y_j)``.
``Y=None`` means ``Y = X``. Parameterisations and defaults follow
``sklearn.metrics.pairwise``: ``gamma`` defaults to ``1 / d``.
"""

from __future__ import annotations

from typing import Callable, Optional

import numpy as np

Array = np.ndarray
Kernel = Callable[..., Array]


def _check_XY(X, Y) -> tuple[Array, Array]:
    X = np.asarray(X, dtype=float)
    Y = X if Y is None else np.asarray(Y, dtype=float)
    if X.ndim != 2 or Y.ndim != 2:
        raise ValueError(f"X and Y must be 2-d, got shapes {X.shape} and {Y.shape}")
    if X.shape[1] != Y.shape[1]:
        raise ValueError(f"X has {X.shape[1]} features but Y has {Y.shape[1]}")
    return X, Y


def _gamma(gamma: Optional[float], X: Array) -> float:
    if gamma is None:
        return 1.0 / X.shape[1]
    if gamma <= 0:
        raise ValueError(f"gamma must be positive, got {gamma}")
    return float(gamma)


def squared_distances(X, Y=None) -> Array:
    """Pairwise squared Euclidean distances ``||x_i - y_j||^2``, shape ``(n, m)``.

    Uses ``||x||^2 + ||y||^2 - 2 x.y``; round-off negatives are clipped to 0
    and the diagonal is exactly 0 when ``Y`` is None.
    """
    same = Y is None
    X, Y = _check_XY(X, Y)
    x_sq = np.sum(X**2, axis=1)[:, None]  # (n, 1)
    y_sq = x_sq.T if same else np.sum(Y**2, axis=1)[None, :]  # (1, m)
    D = x_sq + y_sq - 2.0 * (X @ Y.T)
    np.maximum(D, 0.0, out=D)
    if same:
        np.fill_diagonal(D, 0.0)
        D = 0.5 * (D + D.T)  # exact symmetry despite round-off in X @ X.T
    return D


def linear_kernel(X, Y=None) -> Array:
    """``k(x, y) = x . y``."""
    X, Y = _check_XY(X, Y)
    return X @ Y.T


def polynomial_kernel(X, Y=None, degree: int = 3, gamma: Optional[float] = None,
                      coef0: float = 1.0) -> Array:
    """``k(x, y) = (gamma x . y + coef0) ** degree``, ``gamma`` defaulting to 1/d."""
    if int(degree) != degree or degree < 1:
        raise ValueError(f"degree must be a positive integer, got {degree}")
    X, Y = _check_XY(X, Y)
    return (_gamma(gamma, X) * (X @ Y.T) + coef0) ** int(degree)


def rbf_kernel(X, Y=None, gamma: Optional[float] = None) -> Array:
    """``k(x, y) = exp(-gamma ||x - y||^2)``, ``gamma`` defaulting to 1/d."""
    X_arr, _ = _check_XY(X, Y)
    return np.exp(-_gamma(gamma, X_arr) * squared_distances(X, Y))


_KERNELS = {
    "linear": linear_kernel,
    "poly": polynomial_kernel,
    "polynomial": polynomial_kernel,
    "rbf": rbf_kernel,
}


def make_kernel(kernel="rbf", **params) -> Kernel:
    """Return ``k(X, Y=None)`` for a kernel name or callable, with ``params`` bound.

    ``make_kernel("rbf", gamma=0.5)(X)`` equals ``rbf_kernel(X, gamma=0.5)``.
    """
    if callable(kernel):
        fn = kernel
    elif kernel in _KERNELS:
        fn = _KERNELS[kernel]
    else:
        raise ValueError(f"unknown kernel {kernel!r}; expected one of "
                         f"{sorted(_KERNELS)} or a callable")

    def k(X, Y=None):
        return fn(X, Y, **params)

    k.__name__ = getattr(fn, "__name__", "kernel")
    k.params = dict(params)
    return k
