"""k-means clustering by Lloyd's algorithm (notes ch. 10).

Coordinate descent on the distortion ``J(c, mu) = sum_i ||x_i - mu_{c_i}||^2``:
the assign step ``c_i := argmin_j ||x_i - mu_j||^2`` minimises J over c with mu
fixed, the update step ``mu_j := mean of the points with c_i = j`` minimises it
over mu with c fixed, so J never increases. J is not convex; ``n_init`` restarts
keep the run with the lowest J.

Design: ``design/mixture/kmeans.md``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from mlfs.core.kernels import squared_distances
from mlfs.core.validation import check_X
from mlfs.mixture.base import INITS, init_centroids

Array = np.ndarray


@dataclass(frozen=True)
class LloydResult:
    """One run of Lloyd's algorithm from one start."""

    centers: Array  # (k, p), mu at the end
    labels: Array  # (n,), the nearest-centroid assignment for ``centers``
    inertia: float  # J(labels, centers)
    history: Array  # (n_iter + 1,), J at the start and after each update + assign
    center_path: Array  # (n_iter + 1, k, p), the centroids each ``history`` entry is measured at
    n_iter: int
    converged: bool


def distortion(X, centers, labels) -> float:
    """The notes' distortion ``J(c, mu) = sum_i ||x_i - mu_{c_i}||^2``, from the differences."""
    diff = np.asarray(X, dtype=float) - np.asarray(centers, dtype=float)[labels]
    return float(np.einsum("ij,ij->", diff, diff))


def assign(X, centers) -> tuple[Array, Array]:
    """The assign step: nearest centroid's index and squared distance for every row."""
    D = squared_distances(X, centers)  # (n, k)
    labels = np.argmin(D, axis=1)
    return labels, D[np.arange(len(labels)), labels]


def _update(X: Array, labels: Array, k: int) -> Array:
    """The update step: each centroid becomes the mean of its points.

    An empty cluster's centroid moves onto the point farthest from its own new
    centroid. With c fixed an empty centroid adds nothing to J, so this keeps J
    unchanged, and the next assign step can only lower it.
    """
    counts = np.bincount(labels, minlength=k)
    sums = np.zeros((k, X.shape[1]))
    np.add.at(sums, labels, X)
    nonempty = counts > 0
    centers = np.empty_like(sums)
    centers[nonempty] = sums[nonempty] / counts[nonempty, None]
    empty = np.flatnonzero(~nonempty)
    if empty.size:
        diff = X - centers[labels]
        far = np.argsort(-np.einsum("ij,ij->i", diff, diff), kind="stable")[:empty.size]
        centers[empty] = X[far]
    return centers


def lloyd(X, centers, max_iter: int = 300, tol: float = 1e-4) -> LloydResult:
    """Run the notes' k-means loop from ``centers`` (not modified) until it converges.

    Stops when no assignment changes, when the centroids' total squared shift is
    at most ``tol`` times the mean per-feature variance of ``X`` (scikit-learn's
    rule), or after ``max_iter`` rounds of update then assign.
    """
    X = np.asarray(X, dtype=float)
    centers = np.array(centers, dtype=float)
    k = centers.shape[0]
    threshold = tol * float(np.mean(np.var(X, axis=0)))
    labels, _ = assign(X, centers)
    history = [distortion(X, centers, labels)]
    path = [centers.copy()]
    converged = False
    for _ in range(max_iter):
        new_centers = _update(X, labels, k)  # min over mu, c fixed
        new_labels, _ = assign(X, new_centers)  # min over c, mu fixed
        shift = float(np.sum((new_centers - centers) ** 2))
        unchanged = np.array_equal(new_labels, labels)
        centers, labels = new_centers, new_labels
        history.append(distortion(X, centers, labels))
        path.append(centers.copy())
        if unchanged or shift <= threshold:
            converged = True
            break
    return LloydResult(centers, labels, history[-1], np.array(history), np.stack(path),
                       len(history) - 1, converged)


class KMeans:
    """k-means clustering (notes ch. 10) with ``n_init`` restarts, keeping the lowest J."""

    def __init__(self, n_clusters: int = 8, init="k-means++", n_init: int = 10,
                 max_iter: int = 300, tol: float = 1e-4, seed: Optional[int] = None):
        if n_clusters < 1:
            raise ValueError(f"n_clusters must be >= 1, got {n_clusters}")
        if n_init < 1:
            raise ValueError(f"n_init must be >= 1, got {n_init}")
        if max_iter < 1:
            raise ValueError(f"max_iter must be >= 1, got {max_iter}")
        if tol < 0:
            raise ValueError(f"tol must be >= 0, got {tol}")
        if isinstance(init, str) and init not in INITS:
            raise ValueError(f"init must be one of {INITS} or an array, got {init!r}")
        self.n_clusters = n_clusters
        self.init = init
        self.n_init = n_init
        self.max_iter = max_iter
        self.tol = tol
        self.seed = seed

    def fit(self, X) -> "KMeans":
        """Run Lloyd's algorithm from ``n_init`` starts and keep the lowest J; returns ``self``."""
        X = check_X(X)
        rng = np.random.default_rng(self.seed)
        n_runs = self.n_init if isinstance(self.init, str) else 1
        best, inertias = None, []
        for _ in range(n_runs):
            start = init_centroids(X, self.n_clusters, self.init, rng)
            run = lloyd(X, start, self.max_iter, self.tol)
            inertias.append(run.inertia)
            if best is None or run.inertia < best.inertia:
                best = run
        self.cluster_centers_ = best.centers
        self.labels_ = best.labels
        self.inertia_ = best.inertia
        self.inertia_history_ = best.history
        self.n_iter_ = best.n_iter
        self.converged_ = best.converged
        self.run_inertias_ = np.array(inertias)
        self.n_features_in_ = X.shape[1]
        return self

    def fit_predict(self, X) -> Array:
        """``fit(X)``, then the training labels ``(n,)``."""
        return self.fit(X).labels_

    def _check_fitted(self) -> None:
        if not hasattr(self, "cluster_centers_"):
            raise RuntimeError("KMeans is not fitted; call fit first")

    def predict(self, X) -> Array:
        """Index of the nearest centroid for each row, shape ``(m,)``."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        return assign(X, self.cluster_centers_)[0]

    def transform(self, X) -> Array:
        """Euclidean distance from each row to each centroid, shape ``(m, k)``."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        return np.sqrt(squared_distances(X, self.cluster_centers_))

    def score(self, X) -> float:
        """``-J`` of ``X`` assigned to the fitted centroids (higher is better)."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        labels, _ = assign(X, self.cluster_centers_)
        return -distortion(X, self.cluster_centers_, labels)
