"""Shared pieces of the decomp package: normalising, covariance, eigenvectors, whitening.

The notes' preprocessing for PCA (ch. 12: subtract the mean, optionally divide
by the standard deviation), the empirical covariance ``Sigma = (1/n) Xc^T Xc``,
its top eigenvectors with a fixed sign rule, and the PCA whitening matrix that
ICA starts from. They live here so ``pca.py`` and ``ica.py`` share them
without importing each other.

Design: ``design/decomp/base.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

Array = np.ndarray


def standardize(X, scale: bool = False) -> tuple[Array, Array]:
    """Per-feature mean and (with ``scale``) n-divided std; a constant feature gets std 1."""
    X = np.asarray(X, dtype=float)
    mean = X.mean(axis=0)
    if not scale:
        return mean, np.ones(X.shape[1])
    std = X.std(axis=0)
    std[std == 0.0] = 1.0
    return mean, std


def covariance(Xc) -> Array:
    """The empirical covariance ``(1/n) Xc^T Xc`` of centred data, exactly symmetric."""
    Xc = np.asarray(Xc, dtype=float)
    S = Xc.T @ Xc / Xc.shape[0]
    return (S + S.T) / 2.0


def flip_signs(V) -> Array:
    """Each row times +-1 so its largest-magnitude entry is positive (scikit-learn's rule)."""
    V = np.array(V, dtype=float)
    big = np.argmax(np.abs(V), axis=1)
    signs = np.sign(V[np.arange(V.shape[0]), big])
    signs[signs == 0] = 1.0
    return V * signs[:, None]


def top_eigh(S, k: Optional[int] = None) -> tuple[Array, Array]:
    """Top ``k`` eigenpairs of symmetric ``S``: values decreasing ``(k,)``, unit rows ``(k, p)``."""
    S = np.asarray(S, dtype=float)
    if S.ndim != 2 or S.shape[0] != S.shape[1]:
        raise ValueError(f"S must be square, got shape {S.shape}")
    p = S.shape[0]
    k = p if k is None else k
    if not 1 <= k <= p:
        raise ValueError(f"k must be in 1..{p}, got {k}")
    values, vectors = np.linalg.eigh(S)  # ascending, eigenvectors as columns
    order = np.argsort(values)[::-1][:k]
    return np.maximum(values[order], 0.0), flip_signs(vectors[:, order].T)


def whitening_matrix(Xc, rtol: float = 1e-10) -> Array:
    """PCA whitening ``K = Lambda^{-1/2} U^T``: ``Xc K^T`` has covariance exactly I."""
    values, vectors = top_eigh(covariance(Xc))
    if values[-1] <= rtol * values[0]:
        raise ValueError("the data's covariance is singular (n < p or dependent features); "
                         "it cannot be whitened")
    return vectors / np.sqrt(values)[:, None]
