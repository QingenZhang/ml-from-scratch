"""Naive Bayes in the two event models of notes 4.2.2, with Laplace smoothing (4.2.1).

``BernoulliNB``: one coin per feature and class, ``p(x_j = 1 | y = k) = phi_{j|k}``.
``MultinomialNB``: each word of a document drawn from one distribution over the
vocabulary per class; the likelihood of a word sequence depends only on its
counts, so ``X`` is the count matrix (``bag_of_words`` builds it from sequences).
``alpha`` is the pseudo-count (``alpha = 1`` is Laplace, ``alpha = 0`` the MLE).

Design: ``design/generative/naive_bayes.md``.
"""

from __future__ import annotations

from typing import Sequence

import numpy as np

from mlfs.generative.base import GenerativeClassifier

Array = np.ndarray


def _check_alpha(alpha) -> float:
    alpha = float(alpha)
    if not np.isfinite(alpha) or alpha < 0:
        raise ValueError(f"alpha must be a finite number >= 0, got {alpha}")
    return alpha


def _log_prob(num: Array, den: Array) -> Array:
    """``log(num / den)`` with ``log 0 = -inf`` allowed (the ``alpha = 0`` case)."""
    with np.errstate(divide="ignore"):
        return np.log(num) - np.log(den)


def _count_log_likelihood(C: Array, log_P: Array) -> Array:
    """``C @ log_P.T`` with ``0 * log 0 = 0`` and ``c * log 0 = -inf`` for ``c > 0``."""
    impossible = ~np.isfinite(log_P)  # zero-probability outcomes
    out = C @ np.where(impossible, 0.0, log_P).T
    if np.any(impossible):
        hits = (C > 0).astype(float) @ impossible.T.astype(float)  # (n, K)
        out[hits > 0] = -np.inf
    return out


def bag_of_words(documents: Sequence[Sequence[int]], n_words: int) -> Array:
    """Counts ``(n, n_words)`` from documents given as sequences of word indices (notes 4.2.2)."""
    n_words = int(n_words)
    if n_words < 1:
        raise ValueError(f"n_words must be >= 1, got {n_words}")
    counts = np.zeros((len(documents), n_words))
    for i, doc in enumerate(documents):  # documents differ in length
        words = np.asarray(doc)
        if words.size == 0:
            continue
        if words.ndim != 1 or not np.issubdtype(words.dtype, np.integer):
            raise ValueError(f"document {i} must be a 1-d sequence of integer word indices")
        if words.min() < 0 or words.max() >= n_words:
            raise ValueError(f"document {i} has a word index outside 0..{n_words - 1}")
        counts[i] = np.bincount(words, minlength=n_words)
    return counts


class BernoulliNB(GenerativeClassifier):
    """Naive Bayes in the Bernoulli event model (notes 4.2): binary features."""

    def __init__(self, alpha=1.0, binarize=0.0, priors=None):
        super().__init__(priors=priors)
        self.alpha = _check_alpha(alpha)
        self.binarize = binarize

    def _check_features(self, X: Array) -> Array:
        if self.binarize is not None:
            return (X > self.binarize).astype(float)
        if not np.all((X == 0) | (X == 1)):
            raise ValueError("BernoulliNB with binarize=None needs 0/1 features")
        return X

    def _fit_conditional(self, X: Array, idx: Array) -> None:
        K = len(self.classes_)
        ones = np.zeros((K, X.shape[1]))
        np.add.at(ones, idx, X)  # sum_i 1{x_j = 1 and y = k}
        num = ones + self.alpha
        den = self.class_count_[:, None] + 2.0 * self.alpha  # x_j takes 2 values
        self.feature_count_ = ones
        self.feature_prob_ = num / den
        self.feature_log_prob_ = _log_prob(num, den)
        self._log_one_minus_ = _log_prob(den - num, den)  # log(1 - phi)

    def _conditional_log_likelihood(self, X: Array) -> Array:
        # sum_j x_j log phi_jk + (1 - x_j) log(1 - phi_jk)
        return (_count_log_likelihood(X, self.feature_log_prob_)
                + _count_log_likelihood(1.0 - X, self._log_one_minus_))


class MultinomialNB(GenerativeClassifier):
    """Naive Bayes in the multinomial event model (notes 4.2.2): word counts."""

    def __init__(self, alpha=1.0, priors=None):
        super().__init__(priors=priors)
        self.alpha = _check_alpha(alpha)

    def _check_features(self, X: Array) -> Array:
        if np.any(X < 0):
            raise ValueError("MultinomialNB needs non-negative counts")
        return X

    def _fit_conditional(self, X: Array, idx: Array) -> None:
        K, V = len(self.classes_), X.shape[1]
        words = np.zeros((K, V))
        np.add.at(words, idx, X)  # sum_i 1{y = k} c_v
        num = words + self.alpha
        den = num.sum(axis=1, keepdims=True)  # alpha |V| + total words in class k
        if np.any(den == 0):
            empty = self.classes_[den[:, 0] == 0]
            raise ValueError(f"classes {empty} have no words and alpha = 0: phi is 0/0")
        self.feature_count_ = words
        self.feature_prob_ = num / den
        self.feature_log_prob_ = _log_prob(num, den)

    def _conditional_log_likelihood(self, X: Array) -> Array:
        return _count_log_likelihood(X, self.feature_log_prob_)  # sum_v c_v log phi_vk
