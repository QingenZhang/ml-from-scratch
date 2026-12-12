"""Binary logistic regression as a GLM with the Bernoulli family (notes 2.1, 3.2.2).

Only the family lives here; the loss, gradient, Hessian and solvers come from
:class:`mlfs.glm.base.GLM`. With ``mean = sigmoid`` the base class's generic
gradient ``A^T (mu - y) / n`` is the notes' eq. 2.2 (negated, averaged).

Design: ``design/glm/logistic.md``.
"""

from __future__ import annotations

import numpy as np

from mlfs.core.metrics import accuracy_score
from mlfs.core.numerics import log_sigmoid, sigmoid
from mlfs.core.validation import encode_labels
from mlfs.glm.base import GLM, ExponentialFamily, _lookup_labels

Array = np.ndarray


class Bernoulli(ExponentialFamily):
    """Bernoulli(phi) with ``eta = logit(phi)``, ``T(y) = y``, ``a(eta) = log(1 + e^eta)``."""

    n_outputs = 1

    def sufficient_stat(self, y) -> Array:
        return np.asarray(y, dtype=float)[:, None]

    def log_partition(self, eta) -> Array:
        # log(1 + e^eta) = -log sigmoid(-eta): finite at eta = +-1000
        return -log_sigmoid(-np.asarray(eta, dtype=float)[:, 0])

    def mean(self, eta) -> Array:
        return sigmoid(eta)

    def covariance(self, eta) -> Array:
        s = sigmoid(eta)
        return (s * (1.0 - s))[:, :, None]

    def link(self, mu) -> Array:
        mu = np.asarray(mu, dtype=float)
        if np.any(mu <= 0) or np.any(mu >= 1):
            raise ValueError("the Bernoulli link needs 0 < mu < 1 (are all labels one class?)")
        return np.log(mu) - np.log1p(-mu)

    def log_base_measure(self, y) -> Array:
        return np.zeros(np.asarray(y).shape[0])


class LogisticRegression(GLM):
    """Binary logistic regression; ``classes_[1]`` is the positive class."""

    def _targets(self, y, fitting: bool) -> Array:
        if fitting:
            classes, idx = encode_labels(y)
            if len(classes) != 2:
                raise ValueError(
                    f"LogisticRegression needs exactly 2 classes, got {len(classes)}"
                    + ("; use SoftmaxRegression" if len(classes) > 2 else ""))
            self.classes_ = classes
            return idx
        return _lookup_labels(self.classes_, y)

    def _make_family(self) -> Bernoulli:
        return Bernoulli()

    def predict_proba(self, X) -> Array:
        """``[1 - p, p]`` per row, columns in the order of ``classes_``."""
        p = self.predict_mean(X)
        return np.column_stack([1.0 - p, p])

    def predict(self, X) -> Array:
        """``classes_[1]`` where the logit is positive, else ``classes_[0]``."""
        return self.classes_[(self.decision_function(X) > 0).astype(int)]

    def score(self, X, y) -> float:
        """Accuracy of :meth:`predict`; an unseen label raises ``ValueError``."""
        _lookup_labels(self.classes_, y)
        return accuracy_score(np.asarray(y), self.predict(X))
