"""Train/test splits and k-fold cross-validation.

``train_test_split`` makes one random hold-out split, ``KFold`` yields the
index arrays for k-fold cross-validation, and ``cross_val_score`` fits a
fresh copy of a model on each fold and scores it.
"""

from __future__ import annotations

import copy
import math
from typing import Callable, Iterator, Optional

import numpy as np

Array = np.ndarray


def _n_samples(arrays) -> int:
    if not arrays:
        raise ValueError("at least one array is required")
    lengths = {len(a) for a in arrays}
    if len(lengths) != 1:
        raise ValueError(f"arrays have different lengths: {sorted(lengths)}")
    return lengths.pop()


def train_test_split(*arrays, test_size: float = 0.25, shuffle: bool = True,
                     seed: Optional[int] = 0) -> list:
    """Split arrays into ``[a_train, a_test, b_train, b_test, ...]``.

    ``test_size`` is a fraction in (0, 1), giving ``ceil(test_size * n)``
    test rows, or an integer number of test rows.
    """
    arrays = [np.asarray(a) for a in arrays]
    n = _n_samples(arrays)
    if isinstance(test_size, (int, np.integer)):
        n_test = int(test_size)
    elif 0.0 < test_size < 1.0:
        n_test = math.ceil(test_size * n)
    else:
        raise ValueError(f"test_size must be a fraction in (0, 1) or an int, "
                         f"got {test_size}")
    if not 0 < n_test < n:
        raise ValueError(f"split of {n} samples leaves an empty side "
                         f"(n_test={n_test})")

    order = np.random.default_rng(seed).permutation(n) if shuffle else np.arange(n)
    test_idx, train_idx = order[:n_test], order[n_test:]
    out = []
    for a in arrays:
        out += [a[train_idx], a[test_idx]]
    return out


class KFold:
    """K-fold cross-validation indices.

    The first ``n % n_splits`` folds have one extra row (scikit-learn's
    rule), so without shuffling the folds equal scikit-learn's ``KFold``.
    """

    def __init__(self, n_splits: int = 5, shuffle: bool = False,
                 seed: Optional[int] = None):
        if int(n_splits) != n_splits or n_splits < 2:
            raise ValueError(f"n_splits must be an integer >= 2, got {n_splits}")
        self.n_splits = int(n_splits)
        self.shuffle = shuffle
        self.seed = seed

    def split(self, X) -> Iterator[tuple[Array, Array]]:
        """Yield ``(train_idx, test_idx)`` for each fold. Only ``len(X)`` is used."""
        n = len(X)
        if self.n_splits > n:
            raise ValueError(f"cannot make {self.n_splits} folds from {n} samples")
        order = (np.random.default_rng(self.seed).permutation(n)
                 if self.shuffle else np.arange(n))
        sizes = np.full(self.n_splits, n // self.n_splits)
        sizes[: n % self.n_splits] += 1
        start = 0
        for size in sizes:
            stop = start + size
            test_idx = order[start:stop]
            train_idx = np.concatenate([order[:start], order[stop:]])
            yield train_idx, test_idx
            start = stop

    def __repr__(self) -> str:
        return (f"KFold(n_splits={self.n_splits}, shuffle={self.shuffle}, "
                f"seed={self.seed})")


def cross_val_score(model, X, y, metric: Callable[[Array, Array], float],
                    n_splits: int = 5, shuffle: bool = True,
                    seed: Optional[int] = 0, method: str = "predict") -> Array:
    """Score ``model`` on each of ``n_splits`` folds; returns one score per fold.

    Each fold fits a deep copy of ``model`` on the training rows, calls
    ``getattr(copy, method)`` on the held-out rows, and applies
    ``metric(y_test, prediction)``. The caller's ``model`` is never fitted.
    """
    X = np.asarray(X)
    y = np.asarray(y)
    _n_samples([X, y])
    scores = []
    for train_idx, test_idx in KFold(n_splits, shuffle, seed).split(X):
        fold_model = copy.deepcopy(model)
        fold_model.fit(X[train_idx], y[train_idx])
        prediction = getattr(fold_model, method)(X[test_idx])
        scores.append(metric(y[test_idx], prediction))
    return np.array(scores, dtype=float)
