"""Input checks and small data transforms shared by every model.

``check_X`` and ``check_Xy`` turn user input into validated float64 copies,
``add_intercept`` prepends the notes' ``x_0 = 1`` column, and
``encode_labels`` maps class labels to indices ``0..K-1``. They live in
``core`` so that no model package has to import another to get them.

Design: ``design/core/validation.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

Array = np.ndarray


def _check_finite(a: Array, name: str) -> None:
    if not np.all(np.isfinite(a)):
        raise ValueError(f"{name} contains NaN or inf")


def check_X(X, n_features: Optional[int] = None) -> Array:
    """A float copy of ``X`` after checking it is 2-d, non-empty and finite.

    With ``n_features``, also checks that ``X`` has that many columns.
    """
    X = np.array(X, dtype=float)  # always a copy
    if X.ndim != 2:
        raise ValueError(f"X must be 2-d, got shape {X.shape}")
    if X.shape[0] == 0:
        raise ValueError("X has no rows")
    if n_features is not None and X.shape[1] != n_features:
        raise ValueError(f"X must have shape (n, {n_features}), got {X.shape}")
    _check_finite(X, "X")
    return X


def check_Xy(X, y) -> tuple[Array, Array]:
    """Float copies of ``X`` (2-d) and a real-valued ``y`` (1-d), after checking both."""
    X = check_X(X)
    y = np.array(y, dtype=float)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-d, got shape {y.shape}")
    if X.shape[0] != y.shape[0]:
        raise ValueError(f"X has {X.shape[0]} rows but y has {y.shape[0]}")
    _check_finite(y, "y")
    return X, y


def add_intercept(X, fit_intercept: bool = True) -> Array:
    """``X`` with a leading column of ones (the notes' ``x_0 = 1``), or a float copy."""
    X = np.array(X, dtype=float)
    if not fit_intercept:
        return X
    return np.column_stack([np.ones(X.shape[0]), X])


def encode_labels(y) -> tuple[Array, Array]:
    """Sorted unique labels ``classes`` and indices ``idx`` with ``classes[idx] == y``."""
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-d, got shape {y.shape}")
    if y.size == 0:
        raise ValueError("y is empty")
    classes, idx = np.unique(y, return_inverse=True)
    return classes, idx.astype(int)


def lookup_labels(classes, y) -> Array:
    """Indices of ``y`` in the sorted ``classes`` from ``encode_labels``.

    Raises ``ValueError`` if ``y`` is not 1-d or holds a label not in ``classes``.
    """
    classes = np.asarray(classes)
    y = np.asarray(y)
    if y.ndim != 1:
        raise ValueError(f"y must be 1-d, got shape {y.shape}")
    idx = np.searchsorted(classes, y)
    idx = np.clip(idx, 0, len(classes) - 1)
    unseen = classes[idx] != y
    if np.any(unseen):
        raise ValueError(f"y contains labels not seen in fit: {np.unique(y[unseen])}")
    return idx.astype(int)
