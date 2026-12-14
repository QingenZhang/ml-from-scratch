"""Shared pieces of the mixture package: step 1 of k-means, the initial centroids.

``random_centroids`` is the notes' suggestion (ch. 10: k distinct training
examples at random); ``kmeans_plusplus`` is D^2 seeding (Arthur and
Vassilvitskii, 2007), one draw per centroid. Both live here so k-means and
the GMM (later) share them without importing each other.

Design: ``design/mixture/base.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.kernels import squared_distances
from mlfs.core.validation import check_X

Array = np.ndarray

INITS = ("k-means++", "random")


def random_centroids(X: Array, n_clusters: int, rng: np.random.Generator) -> Array:
    """``n_clusters`` distinct rows of ``X``, drawn uniformly without replacement."""
    idx = rng.choice(X.shape[0], size=n_clusters, replace=False)
    return X[idx].copy()


def kmeans_plusplus(X: Array, n_clusters: int, rng: np.random.Generator) -> Array:
    """k-means++ seeding: each next centroid is a row drawn with probability D(x)^2 / sum D^2."""
    n = X.shape[0]
    centers = np.empty((n_clusters, X.shape[1]))
    first = rng.integers(n)
    centers[0] = X[first]
    closest = squared_distances(X, centers[:1])[:, 0]  # D(x)^2 to the nearest chosen centroid
    closest[first] = 0.0
    for j in range(1, n_clusters):
        total = closest.sum()
        i = rng.choice(n, p=closest / total) if total > 0 else rng.integers(n)
        centers[j] = X[i]
        np.minimum(closest, squared_distances(X, X[i:i + 1])[:, 0], out=closest)
        closest[i] = 0.0  # exactly zero, so a chosen point is never drawn again
    return centers


def init_centroids(X, n_clusters: int, init="k-means++", rng=None) -> Array:
    """Initial centroids ``(k, p)``: by name (``"k-means++"``, ``"random"``) or a given array."""
    X = check_X(X)
    n, p = X.shape
    if not 1 <= n_clusters <= n:
        raise ValueError(f"n_clusters must be in 1..{n} (the number of rows), got {n_clusters}")
    if isinstance(init, str):
        if init not in INITS:
            raise ValueError(f"init must be one of {INITS} or an array, got {init!r}")
        rng = rng if isinstance(rng, np.random.Generator) else np.random.default_rng(rng)
        return (kmeans_plusplus if init == "k-means++" else random_centroids)(X, n_clusters, rng)
    centers = check_X(init)  # a finite float copy
    if centers.shape != (n_clusters, p):
        raise ValueError(f"init must have shape ({n_clusters}, {p}), got {centers.shape}")
    return centers
