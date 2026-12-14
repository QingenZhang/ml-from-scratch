"""A linear SVM in the primal by Pegasos (stochastic subgradient descent).

Minimises the soft-margin primal of notes 6.7 divided by ``nC``,

    J(w, b) = (lambda/2) ||w||^2 + (1/n) sum_i max(0, 1 - y_i (w^T x_i + b)),

with step ``eta_t = 1 / (lambda t)`` on a random minibatch, and an optional
projection onto the ball ``||w|| <= 1/sqrt(lambda)`` that holds the optimum
(Shalev-Shwartz et al., 2011; not in the notes). ``b`` is unpenalised, as in
6.7 and scikit-learn's SVC.

Design: ``design/svm/pegasos.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.validation import check_X, lookup_labels
from mlfs.svm.base import MarginClassifier, hinge_objective

Array = np.ndarray


class PegasosSVM(MarginClassifier):
    """Linear soft-margin SVM trained by Pegasos; ``alpha`` is the paper's lambda."""

    def __init__(self, alpha: float = 1e-2, n_epochs: int = 50, batch_size: int = 1,
                 project: bool = True, average: bool = False, seed: Optional[int] = 0):
        if not alpha > 0:
            raise ValueError(f"alpha must be > 0, got {alpha}")
        if int(n_epochs) != n_epochs or n_epochs < 1:
            raise ValueError(f"n_epochs must be a positive integer, got {n_epochs}")
        if int(batch_size) != batch_size or batch_size < 1:
            raise ValueError(f"batch_size must be a positive integer, got {batch_size}")
        self.alpha = alpha
        self.n_epochs = int(n_epochs)
        self.batch_size = int(batch_size)
        self.project = project
        self.average = average
        self.seed = seed

    def _run(self, X: Array, y: Array):
        n, p = X.shape
        lam, k = float(self.alpha), self.batch_size
        steps_per_epoch = -(-n // k)  # ceil(n / k)
        T = self.n_epochs * steps_per_epoch
        batches = np.random.default_rng(self.seed).integers(n, size=(T, k))
        radius = 1.0 / np.sqrt(lam)

        w, b = np.zeros(p), 0.0
        w_sum, b_sum, n_avg = np.zeros(p), 0.0, 0
        start_avg = T // 2  # average the second half of the run
        history = [hinge_objective(X, y, w, b, lam)[0]]
        for t in range(1, T + 1):
            idx = batches[t - 1]
            _, g_w, g_b = hinge_objective(X[idx], y[idx], w, b, lam)
            eta = 1.0 / (lam * t)
            w = w - eta * g_w  # = (1 - eta lambda) w + (eta/k) sum_{margin<1} y_i x_i
            b = b - eta * g_b
            if self.project:
                norm = np.linalg.norm(w)
                if norm > radius:
                    w = w * (radius / norm)
            if self.average and t > start_avg:
                w_sum += w
                b_sum += b
                n_avg += 1
            if t % steps_per_epoch == 0:
                w_rep, b_rep = (w_sum / n_avg, b_sum / n_avg) if n_avg else (w, b)
                history.append(hinge_objective(X, y, w_rep, b_rep, lam)[0])
        if self.average and n_avg:
            w, b = w_sum / n_avg, b_sum / n_avg
        return w, b, T, np.array(history)

    def fit(self, X, y) -> "PegasosSVM":
        """Run Pegasos from ``w = 0, b = 0``; returns ``self``."""
        X = check_X(X)
        y_pm = self._encode(y, X.shape[0])
        w, b, T, history = self._run(X, y_pm)
        self.coef_ = w
        self.intercept_ = float(b)
        self.n_iter_ = T
        self.objective_history_ = history
        self.n_features_in_ = X.shape[1]
        return self

    def _decision(self, X: Array) -> Array:
        return X @ self.coef_ + self.intercept_

    def objective(self, X, y) -> float:
        """The averaged primal ``J(coef_, intercept_)`` on ``(X, y)``."""
        X = self._prepare(X)
        idx = lookup_labels(self.classes_, y)
        y_pm = np.where(idx == 1, 1.0, -1.0)
        if y_pm.shape[0] != X.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {y_pm.shape[0]}")
        return hinge_objective(X, y_pm, self.coef_, self.intercept_, float(self.alpha))[0]
