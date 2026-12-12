"""Evaluation metrics: accuracy, log-loss, mean squared error and R^2.

Every metric is a plain function ``metric(y_true, y_pred) -> float`` on 1-d
arrays, so any of them can be passed to ``splits.cross_val_score``.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


def _check_pair(y_true, y_pred, pred_1d: bool = True) -> tuple[Array, Array]:
    """Return both as arrays after checking they are non-empty and the same length.

    ``y_true`` must be 1-d, and so must ``y_pred`` unless ``pred_1d`` is False
    (``log_loss`` takes an ``(n, K)`` probability matrix). Without the 1-d check
    an ``(n, 1)`` prediction would broadcast against ``(n,)`` to ``(n, n)``.
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    if y_true.ndim != 1:
        raise ValueError(f"y_true must be 1-d, got shape {y_true.shape}")
    if y_true.size == 0:
        raise ValueError("empty input")
    if len(y_pred) != len(y_true):
        raise ValueError(
            f"y_true has {len(y_true)} samples but y_pred has {len(y_pred)}"
        )
    if pred_1d and y_pred.ndim != 1:
        raise ValueError(f"y_pred must be 1-d, got shape {y_pred.shape}")
    return y_true, y_pred


def accuracy_score(y_true, y_pred) -> float:
    """Fraction of predictions equal to the true label."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(np.mean(y_true == y_pred))


def log_loss(y_true, proba, eps: float = 1e-15) -> float:
    """Mean negative log-likelihood (cross-entropy) of the true labels.

    Binary: ``proba`` is 1-d, the probability of class 1, and ``y_true`` is
    in {0, 1}. Multiclass: ``proba`` is ``(n, K)`` and ``y_true`` holds class
    indices ``0..K-1``. Probabilities are clipped to ``[eps, 1 - eps]``.
    """
    y_true, proba = _check_pair(y_true, proba, pred_1d=False)
    proba = proba.astype(float)
    if proba.ndim == 1:  # binary: build the two columns [1 - p, p]
        proba = np.column_stack([1.0 - proba, proba])
    elif proba.ndim != 2:
        raise ValueError(f"proba must be 1-d or 2-d, got shape {proba.shape}")
    n, K = proba.shape
    labels = y_true.astype(int)
    if not np.array_equal(labels, y_true) or labels.min() < 0 or labels.max() >= K:
        raise ValueError(f"y_true must hold integer class indices in 0..{K - 1}")
    p_true = np.clip(proba[np.arange(n), labels], eps, 1.0 - eps)
    return float(-np.mean(np.log(p_true)))


def mean_squared_error(y_true, y_pred) -> float:
    """Mean of the squared residuals ``(y_true - y_pred)^2``."""
    y_true, y_pred = _check_pair(y_true, y_pred)
    return float(np.mean((y_true.astype(float) - y_pred) ** 2))


def r2_score(y_true, y_pred) -> float:
    """Coefficient of determination ``1 - SS_res / SS_tot``.

    1 is a perfect fit, 0 is no better than predicting the mean, and it is
    negative for worse. For a constant ``y_true`` (``SS_tot = 0``) returns
    1.0 if the prediction is perfect and 0.0 otherwise, as scikit-learn does.
    """
    y_true, y_pred = _check_pair(y_true, y_pred)
    y_true = y_true.astype(float)
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    if ss_tot == 0.0:
        return 1.0 if ss_res == 0.0 else 0.0
    return 1.0 - ss_res / ss_tot
