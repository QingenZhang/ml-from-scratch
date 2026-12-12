"""Softmax (multinomial logistic) regression as a GLM with the categorical family (notes 2.3).

``Theta`` is ``(d, K)``: one parameter vector per class, as in the notes. That
parameterisation is redundant (adding the same vector to every class leaves
the softmax unchanged), so the Hessian is singular: Newton runs with a tiny
ridge, and fitted coefficients are reported centred across classes.

Design: ``design/glm/softmax.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.metrics import accuracy_score
from mlfs.core.numerics import log_softmax, logsumexp, softmax
from mlfs.core.validation import encode_labels
from mlfs.glm.base import GLM, ExponentialFamily, _lookup_labels

Array = np.ndarray


class Categorical(ExponentialFamily):
    """Categorical over ``K`` classes: ``T(y)`` one-hot, ``a(eta) = logsumexp(eta)``."""

    def __init__(self, n_classes: int):
        if n_classes < 2:
            raise ValueError(f"need at least 2 classes, got {n_classes}")
        self.n_outputs = int(n_classes)

    def sufficient_stat(self, y) -> Array:
        return np.eye(self.n_outputs)[np.asarray(y, dtype=int)]

    def log_partition(self, eta) -> Array:
        return logsumexp(eta, axis=1)

    def mean(self, eta) -> Array:
        return softmax(eta, axis=1)

    def covariance(self, eta) -> Array:
        phi = softmax(eta, axis=1)
        # diag(phi_i) - phi_i phi_i^T for every row at once
        C = -np.einsum("ik,iq->ikq", phi, phi)
        C[:, np.arange(self.n_outputs), np.arange(self.n_outputs)] += phi
        return C

    def link(self, mu) -> Array:
        mu = np.asarray(mu, dtype=float)
        if np.any(mu <= 0):
            raise ValueError("the categorical link needs every mu > 0")
        log_mu = np.log(mu)
        return log_mu - log_mu.mean(axis=1, keepdims=True)

    def log_base_measure(self, y) -> Array:
        return np.zeros(np.asarray(y).shape[0])


class SoftmaxRegression(GLM):
    """Multiclass logistic regression with class-centred coefficients."""

    _newton_ridge = 1e-8

    def _targets(self, y, fitting: bool) -> Array:
        if fitting:
            classes, idx = encode_labels(y)
            if len(classes) < 2:
                raise ValueError(f"SoftmaxRegression needs at least 2 classes, got {len(classes)}")
            self.classes_ = classes
            return idx
        return _lookup_labels(self.classes_, y)

    def _make_family(self) -> Categorical:
        return Categorical(len(self.classes_))

    def _store(self, Theta: Array) -> None:
        Theta = Theta - Theta.mean(axis=1, keepdims=True)  # same predictions, one answer
        self.theta_ = Theta
        if self.fit_intercept:
            self.coef_ = Theta[1:].T.copy()
            self.intercept_ = Theta[0].copy()
        else:
            self.coef_ = Theta.T.copy()
            self.intercept_ = np.zeros(Theta.shape[1])

    def predict_proba(self, X) -> Array:
        """Softmax probabilities ``(n, K)``, columns in the order of ``classes_``."""
        return self.predict_mean(X)

    def predict_log_proba(self, X) -> Array:
        """``log_softmax`` of the logits; finite where ``log(predict_proba)`` is not."""
        return log_softmax(self.decision_function(X), axis=1)

    def predict(self, X) -> Array:
        """``classes_[argmax of the logits]``."""
        return self.classes_[np.argmax(self.decision_function(X), axis=1)]

    def score(self, X, y) -> float:
        """Accuracy of :meth:`predict`; an unseen label raises ``ValueError``."""
        _lookup_labels(self.classes_, y)
        return accuracy_score(np.asarray(y), self.predict(X))
