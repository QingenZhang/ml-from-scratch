"""The shared base of the Module 4 SVMs (notes ch. 6), and the kernel helper.

:class:`MarginClassifier` does what the two binary SVMs share: labels mapped
to the notes' ``y in {-1, +1}`` and back, and prediction from the sign of a
score ``f(x) = w^T x + b``. :func:`hinge_objective` is the soft-margin primal
of notes 6.7 divided by ``nC``, with a subgradient. :func:`kernel_function`
binds each kernel only the parameters it takes. Nothing here imports another
``mlfs`` model package.

Design: ``design/svm/base.md``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np

from mlfs.core.kernels import make_kernel
from mlfs.core.metrics import accuracy_score
from mlfs.core.validation import check_X, encode_labels, lookup_labels

Array = np.ndarray

# Parameters each named kernel accepts (core.kernels' signatures).
_KERNEL_PARAMS = {
    "linear": (),
    "rbf": ("gamma",),
    "poly": ("degree", "gamma", "coef0"),
    "polynomial": ("degree", "gamma", "coef0"),
}


def kernel_function(kernel="rbf", gamma=None, degree=3, coef0=1.0) -> Callable:
    """``k(X, Y=None)`` for a kernel name, with only the parameters it takes bound.

    A callable ``kernel`` is returned unchanged.
    """
    if callable(kernel):
        return kernel
    if kernel not in _KERNEL_PARAMS:
        raise ValueError(f"unknown kernel {kernel!r}; expected one of "
                         f"{sorted(_KERNEL_PARAMS)} or a callable")
    given = {"gamma": gamma, "degree": degree, "coef0": coef0}
    return make_kernel(kernel, **{name: given[name] for name in _KERNEL_PARAMS[kernel]})


def hinge_objective(X: Array, y: Array, w: Array, b: float, alpha: float):
    """``(alpha/2)||w||^2 + mean(max(0, 1 - y (X w + b)))`` and a subgradient.

    Returns ``(J, grad_w, grad_b)``. A margin of exactly 1 contributes nothing
    to the subgradient (a valid choice at the kink). ``b`` is not penalised.
    """
    n = X.shape[0]
    margins = y * (X @ w + b)  # functional margins (notes 6.3)
    active = margins < 1.0  # examples with a positive hinge loss
    J = 0.5 * alpha * float(w @ w) + float(np.sum(1.0 - margins[active])) / n
    grad_w = alpha * w - (y[active] @ X[active]) / n
    grad_b = -float(np.sum(y[active])) / n
    return J, grad_w, grad_b


class MarginClassifier:
    """Binary classifier predicting the sign of a score; labels become -1 / +1.

    Subclasses call ``_encode(y, n_rows)`` in ``fit``, set ``n_features_in_``,
    and implement ``_decision(X)`` on an already-checked ``X``.
    """

    def _encode(self, y, n_rows: int) -> Array:
        classes, idx = encode_labels(y)
        if idx.shape[0] != n_rows:
            raise ValueError(f"X has {n_rows} rows but y has {idx.shape[0]}")
        if len(classes) != 2:
            raise ValueError(f"{type(self).__name__} is a binary classifier and needs "
                             f"exactly 2 classes, got {len(classes)} (multiclass is "
                             "out of scope)")
        self.classes_ = classes
        return np.where(idx == 1, 1.0, -1.0)  # classes_[0] -> -1, classes_[1] -> +1

    def _check_fitted(self) -> None:
        if not hasattr(self, "classes_"):
            raise RuntimeError(f"{type(self).__name__} is not fitted; call fit first")

    def _prepare(self, X) -> Array:
        self._check_fitted()
        return check_X(X, n_features=self.n_features_in_)

    def _decision(self, X: Array) -> Array:
        raise NotImplementedError

    def decision_function(self, X) -> Array:
        """Scores ``f(x_i)``, shape ``(n,)``; positive means ``classes_[1]``."""
        return self._decision(self._prepare(X))

    def predict(self, X) -> Array:
        """``classes_[1]`` where the score is positive, else ``classes_[0]``."""
        scores = self.decision_function(X)  # checks fitted before classes_ is touched
        return self.classes_[(scores > 0).astype(int)]

    def score(self, X, y) -> float:
        """Accuracy of :meth:`predict`; an unseen label raises ``ValueError``."""
        self._check_fitted()
        lookup_labels(self.classes_, y)
        return accuracy_score(np.asarray(y), self.predict(X))
