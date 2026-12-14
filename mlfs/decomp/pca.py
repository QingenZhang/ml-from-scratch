"""Principal components analysis (notes ch. 12).

Normalise the data (subtract the mean, optionally divide by the standard
deviation), then keep the top k eigenvectors ``u_1..u_k`` of the empirical
covariance ``Sigma = (1/n) sum_i x_i x_i^T``: the unit vectors maximising the
variance of the projections ``u^T Sigma u``. Each example is represented by
``y_i = (u_1^T x_i, ..., u_k^T x_i)``.

Two solvers give the same answer: ``"eig"`` is the notes' recipe (eigh of
Sigma); ``"svd"`` (default) takes the SVD of the centred data, whose right
singular vectors are Sigma's eigenvectors with ``lambda_j = s_j^2 / n``, and
never forms ``X^T X``.

Design: ``design/decomp/pca.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.validation import check_X
from mlfs.decomp.base import covariance, flip_signs, standardize, top_eigh

Array = np.ndarray

SOLVERS = ("svd", "eig")


def _eigen_svd(Z: Array) -> tuple[Array, Array]:
    """Eigenvalues ``s^2 / n`` (all ``min(n, p)``) and sign-fixed eigenvectors from the thin SVD."""
    _, s, Vt = np.linalg.svd(Z, full_matrices=False)
    return s ** 2 / Z.shape[0], flip_signs(Vt)


def _eigen_eig(Z: Array) -> tuple[Array, Array]:
    """The same from the eigendecomposition of the covariance, truncated to ``min(n, p)``."""
    values, vectors = top_eigh(covariance(Z), min(Z.shape))
    return values, vectors


def _choose_k(ratio: Array, n_components, max_k: int) -> int:
    """Resolve ``n_components`` (None, int or float in (0, 1)) to the number of components kept."""
    if n_components is None:
        return max_k
    if isinstance(n_components, (int, np.integer)):
        if n_components > max_k:
            raise ValueError(f"n_components={n_components} exceeds min(n, p) = {max_k}")
        return int(n_components)
    # smallest k whose cumulative ratio exceeds n_components (scikit-learn's rule)
    return int(min(np.searchsorted(np.cumsum(ratio), n_components, side="right") + 1, max_k))


class PCA:
    """Principal components analysis: the k orthonormal directions of largest variance."""

    def __init__(self, n_components=None, scale: bool = False, whiten: bool = False,
                 solver: str = "svd"):
        if solver not in SOLVERS:
            raise ValueError(f"solver must be one of {SOLVERS}, got {solver!r}")
        if isinstance(n_components, (bool, np.bool_)):
            raise ValueError("n_components must be None, an int or a float")
        if isinstance(n_components, (int, np.integer)):
            if n_components < 1:
                raise ValueError(f"n_components must be >= 1, got {n_components}")
        elif n_components is not None:
            if not isinstance(n_components, (float, np.floating)) or not 0 < n_components < 1:
                raise ValueError(f"a float n_components must be in (0, 1), got {n_components!r}")
        self.n_components = n_components
        self.scale = scale
        self.whiten = whiten
        self.solver = solver

    def fit(self, X) -> "PCA":
        """Normalise ``X``, find its covariance's eigenpairs, keep the top k; returns ``self``."""
        X = check_X(X)
        n, p = X.shape
        self.mean_, self.scale_ = standardize(X, self.scale)
        Z = (X - self.mean_) / self.scale_
        values, vectors = _eigen_svd(Z) if self.solver == "svd" else _eigen_eig(Z)
        total = float(values.sum())
        ratio = values / total if total > 0 else np.zeros_like(values)
        k = _choose_k(ratio, self.n_components, min(n, p))
        if self.whiten and values[k - 1] <= 1e-12 * values[0]:
            raise ValueError("whiten=True needs every kept component to have positive variance; "
                             "lower n_components")
        self.components_ = vectors[:k]
        self.explained_variance_ = values[:k]
        self.explained_variance_ratio_ = ratio[:k]
        self.singular_values_ = np.sqrt(n * values[:k])
        self.total_variance_ = total
        self.n_components_ = k
        self.n_features_in_ = p
        self.n_samples_ = n
        return self

    def _check_fitted(self) -> None:
        if not hasattr(self, "components_"):
            raise RuntimeError("PCA is not fitted; call fit first")

    def transform(self, X) -> Array:
        """Coordinates ``y = U_k (x - mu) / sigma`` (over sqrt(lambda) if whitening), ``(m, k)``."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        Y = ((X - self.mean_) / self.scale_) @ self.components_.T
        if self.whiten:
            Y /= np.sqrt(self.explained_variance_)
        return Y

    def fit_transform(self, X) -> Array:
        """``fit(X).transform(X)``."""
        return self.fit(X).transform(X)

    def inverse_transform(self, Y) -> Array:
        """Back to feature space: x projected onto the k-dim subspace through mu, ``(m, p)``."""
        self._check_fitted()
        Y = check_X(Y, n_features=self.n_components_)
        if self.whiten:
            Y = Y * np.sqrt(self.explained_variance_)
        return (Y @ self.components_) * self.scale_ + self.mean_

    def reconstruction_error(self, X) -> float:
        """Mean over rows of ``||x - x_hat||^2`` in the original units."""
        X = check_X(X, n_features=self.n_features_in_)
        diff = X - self.inverse_transform(self.transform(X))
        return float(np.einsum("ij,ij->", diff, diff) / X.shape[0])
