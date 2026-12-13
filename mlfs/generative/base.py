"""The shared base of the Module 3 generative classifiers (notes ch. 4).

A generative classifier fits a class prior ``p(y)`` and a class-conditional
density ``p(x | y)`` by maximum likelihood, then classifies with Bayes' rule.
:class:`GenerativeClassifier` does the parts every such model shares: labels
and priors, the joint log-likelihood ``log p(x | y = k) + log pi_k``, and
Bayes' rule in log space. A subclass supplies only ``p(x | y)`` through two
hooks. Nothing here imports another ``mlfs`` model package.

Design: ``design/generative/base.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.metrics import accuracy_score
from mlfs.core.numerics import log_softmax
from mlfs.core.validation import check_X, encode_labels, lookup_labels

Array = np.ndarray


class GenerativeClassifier:
    """Bayes' rule on top of a class prior and a class-conditional density.

    Subclasses implement ``_fit_conditional(X, idx)`` and
    ``_conditional_log_likelihood(X)``, and may override ``_check_features``.
    """

    def __init__(self, priors=None):
        self.priors = priors

    # ------------------------------------------------------------ hooks

    def _fit_conditional(self, X: Array, idx: Array) -> None:
        raise NotImplementedError

    def _conditional_log_likelihood(self, X: Array) -> Array:
        raise NotImplementedError

    def _check_features(self, X: Array) -> Array:
        return X

    # -------------------------------------------------------------- fit

    def _resolve_priors(self, counts: Array) -> Array:
        if self.priors is None:
            return counts / counts.sum()
        priors = np.array(self.priors, dtype=float)
        if priors.shape != counts.shape:
            raise ValueError(f"priors must have shape {counts.shape}, got {priors.shape}")
        if np.any(~np.isfinite(priors)) or np.any(priors <= 0):
            raise ValueError("priors must be positive")
        if abs(priors.sum() - 1.0) > 1e-8:
            raise ValueError(f"priors must sum to 1, got {priors.sum()}")
        return priors

    def fit(self, X, y) -> "GenerativeClassifier":
        """Fit the prior and ``p(x | y)`` by maximum likelihood; returns ``self``."""
        X = self._check_features(check_X(X))
        classes, idx = encode_labels(y)
        if idx.shape[0] != X.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {idx.shape[0]}")
        if len(classes) < 2:
            raise ValueError(f"{type(self).__name__} needs at least 2 classes, got {len(classes)}")
        counts = np.bincount(idx, minlength=len(classes)).astype(float)
        priors = self._resolve_priors(counts)
        self.classes_ = classes
        self.class_count_ = counts
        self.priors_ = priors
        self.n_features_in_ = X.shape[1]
        self._fit_conditional(X, idx)
        return self

    # ------------------------------------------------------- prediction

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit first")

    def _prepare(self, X) -> Array:
        self._check_fitted()
        return self._check_features(check_X(X, n_features=self.n_features_in_))

    def predict_joint_log_proba(self, X) -> Array:
        """``log p(x_i | y = k) + log pi_k``, shape ``(n, K)``; may hold ``-inf``."""
        X = self._prepare(X)
        return self._conditional_log_likelihood(X) + np.log(self.priors_)

    def predict_log_proba(self, X) -> Array:
        """Log-posterior ``log p(y = k | x_i)``, ``(n, K)``: Bayes' rule in log space.

        A row whose joint log-likelihoods are all ``-inf`` (the notes' 0/0) is NaN.
        """
        jll = self.predict_joint_log_proba(X)
        with np.errstate(invalid="ignore"):  # -inf - (-inf) on an all -inf row
            return log_softmax(jll, axis=1)

    def predict_proba(self, X) -> Array:
        """Posterior ``p(y = k | x_i)``, ``(n, K)``; rows sum to 1."""
        return np.exp(self.predict_log_proba(X))

    def predict(self, X) -> Array:
        """``classes_[argmax_k p(x | y = k) p(y = k)]``: the denominator p(x) is not needed."""
        jll = self.predict_joint_log_proba(X)  # checks fitted first
        return self.classes_[np.argmax(jll, axis=1)]

    def score(self, X, y) -> float:
        """Accuracy of :meth:`predict`; an unseen label raises ``ValueError``."""
        self._check_fitted()
        lookup_labels(self.classes_, y)
        return accuracy_score(np.asarray(y), self.predict(X))

    def log_likelihood(self, X, y) -> float:
        """Mean joint log-likelihood ``(1/n) sum_i log p(x_i, y_i)``: the notes' l / n."""
        self._check_fitted()
        idx = lookup_labels(self.classes_, y)
        jll = self.predict_joint_log_proba(X)
        if jll.shape[0] != idx.shape[0]:
            raise ValueError(f"X has {jll.shape[0]} rows but y has {idx.shape[0]}")
        return float(np.mean(jll[np.arange(idx.shape[0]), idx]))
