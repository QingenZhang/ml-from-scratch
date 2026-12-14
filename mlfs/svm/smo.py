"""The kernel soft-margin SVM, fitted in the dual by SMO (notes 6.6 to 6.8).

Maximises the dual (6.19 to 6.21)

    W(alpha) = sum_i alpha_i - 1/2 sum_ij y_i y_j alpha_i alpha_j K_ij
    s.t. 0 <= alpha_i <= C,  sum_i alpha_i y_i = 0

two variables at a time (:func:`take_step`), and predicts with (6.15),
``f(x) = sum_i alpha_i y_i K(x_i, x) + b``. Pairs are chosen by the
maximal-violating-pair rule (Keerthi et al., 2001), or at random as in the
CS229 "simplified SMO".

Design: ``design/svm/smo.md``.
"""

from __future__ import annotations

import warnings
from typing import Optional

import numpy as np

from mlfs.core.validation import check_X
from mlfs.svm.base import MarginClassifier, kernel_function

Array = np.ndarray

SELECTIONS = ("max_violating", "random")
_SNAP = 1e-12  # alphas within _SNAP * C of a bound are put on the bound
_MIN_ETA = 1e-12  # curvature used when eta <= 0 (identical points)


def dual_objective(alphas: Array, y: Array, K: Array) -> float:
    """``W(alpha) = sum(alpha) - 1/2 (alpha*y)^T K (alpha*y)`` (notes 6.19)."""
    v = alphas * y
    return float(np.sum(alphas) - 0.5 * v @ K @ v)


def take_step(i: int, j: int, alphas: Array, y: Array, K: Array, u: Array, C: float) -> bool:
    """Maximise W over the pair (alpha_i, alpha_j) in place (notes 6.8); updates ``u``.

    ``u`` is ``K (alpha * y)``, so ``f(x_k) = u_k + b`` and the errors are
    ``E_k = u_k + b - y_k``; ``b`` cancels in ``E_i - E_j``. Returns whether the
    pair moved.
    """
    a_i, a_j = alphas[i], alphas[j]
    s = y[i] * y[j]
    # The segment of the line a_i y_i + a_j y_j = zeta (6.22) inside [0, C]^2
    if s < 0:
        L, H = max(0.0, a_j - a_i), min(C, C + a_j - a_i)
    else:
        L, H = max(0.0, a_i + a_j - C), min(C, a_i + a_j)
    if L >= H:
        return False
    eta = K[i, i] + K[j, j] - 2.0 * K[i, j]  # = ||phi(x_i) - phi(x_j)||^2 >= 0
    eta = max(eta, _MIN_ETA)
    E_diff = (u[i] - y[i]) - (u[j] - y[j])  # E_i - E_j
    a_j_new = min(max(a_j + y[j] * E_diff / eta, L), H)  # unclipped maximiser, clipped
    a_i_new = a_i + s * (a_j - a_j_new)  # stay on the line (6.22)
    eps = _SNAP * C
    a_i_new = 0.0 if a_i_new < eps else (C if a_i_new > C - eps else a_i_new)
    a_j_new = 0.0 if a_j_new < eps else (C if a_j_new > C - eps else a_j_new)
    if a_i_new == a_i and a_j_new == a_j:
        return False
    u += (a_i_new - a_i) * y[i] * K[:, i] + (a_j_new - a_j) * y[j] * K[:, j]
    alphas[i], alphas[j] = a_i_new, a_j_new
    return True


def _up_low(alphas: Array, y: Array, C: float):
    """Masks of the examples whose ``alpha * y`` can go up (I_up) or down (I_low)."""
    pos, neg = y > 0, y < 0
    below_C, above_0 = alphas < C, alphas > 0
    up = (pos & below_C) | (neg & above_0)
    low = (pos & above_0) | (neg & below_C)
    return up, low


def _smo_max_violating(K: Array, y: Array, C: float, tol: float, max_iter: int):
    n = len(y)
    alphas, u = np.zeros(n), np.zeros(n)
    idx = np.arange(n)
    for it in range(max_iter):
        F = u - y  # errors without b
        up, low = _up_low(alphas, y, C)
        i = idx[up][np.argmin(F[up])]
        j = idx[low][np.argmax(F[low])]
        if F[j] - F[i] <= 2.0 * tol:  # KKT (6.16-6.18) hold to tol for some b
            return alphas, u, it, True
        if not take_step(i, j, alphas, y, K, u, C):
            return alphas, u, it, False  # cannot happen for a PSD kernel; avoid a loop
    F = u - y
    up, low = _up_low(alphas, y, C)
    return alphas, u, max_iter, bool(F[low].max() - F[up].min() <= 2.0 * tol)


def _smo_random(K: Array, y: Array, C: float, tol: float, max_passes: int,
                seed: Optional[int], max_sweeps: int):
    n = len(y)
    rng = np.random.default_rng(seed)
    alphas, u, b = np.zeros(n), np.zeros(n), 0.0
    passes = sweeps = 0
    while passes < max_passes and sweeps < max_sweeps:
        sweeps += 1
        changed = 0
        for i in range(n):
            E_i = u[i] + b - y[i]
            if not ((y[i] * E_i < -tol and alphas[i] < C) or (y[i] * E_i > tol and alphas[i] > 0)):
                continue
            j = int(rng.integers(n - 1))
            j += j >= i  # uniform over j != i
            E_j = u[j] + b - y[j]
            a_i, a_j = alphas[i], alphas[j]
            if K[i, i] + K[j, j] - 2.0 * K[i, j] <= 0 or not take_step(i, j, alphas, y, K, u, C):
                continue  # the handout skips eta <= 0
            d_i, d_j = alphas[i] - a_i, alphas[j] - a_j
            # Platt's threshold update
            b1 = b - E_i - y[i] * d_i * K[i, i] - y[j] * d_j * K[i, j]
            b2 = b - E_j - y[i] * d_i * K[i, j] - y[j] * d_j * K[j, j]
            if 0 < alphas[i] < C:
                b = b1
            elif 0 < alphas[j] < C:
                b = b2
            else:
                b = 0.5 * (b1 + b2)
            if abs(d_j) >= 1e-5:  # the handout counts only steps that moved alpha_j
                changed += 1
        passes = passes + 1 if changed == 0 else 0
    return alphas, u, sweeps, passes >= max_passes


def _intercept(alphas: Array, y: Array, u: Array, C: float) -> float:
    """b from the free support vectors (6.18: y f = 1), else the KKT midpoint."""
    free = (alphas > 0) & (alphas < C)
    if np.any(free):
        return float(np.mean(y[free] - u[free]))
    F = u - y
    up, low = _up_low(alphas, y, C)
    return float(-0.5 * (F[low].max() + F[up].min()))


class SVC(MarginClassifier):
    """Binary kernel soft-margin SVM, trained by SMO on the dual."""

    def __init__(self, C: float = 1.0, kernel="rbf", gamma: Optional[float] = None,
                 degree: int = 3, coef0: float = 1.0, tol: float = 1e-3,
                 selection: str = "max_violating", max_iter: int = 1_000_000,
                 max_passes: int = 10, seed: Optional[int] = 0):
        if not C > 0:
            raise ValueError(f"C must be > 0, got {C}")
        if not tol > 0:
            raise ValueError(f"tol must be > 0, got {tol}")
        if selection not in SELECTIONS:
            raise ValueError(f"selection must be one of {SELECTIONS}, got {selection!r}")
        kernel_function(kernel, gamma, degree, coef0)  # fail early on a bad name
        self.C = C
        self.kernel = kernel
        self.gamma = gamma
        self.degree = degree
        self.coef0 = coef0
        self.tol = tol
        self.selection = selection
        self.max_iter = max_iter
        self.max_passes = max_passes
        self.seed = seed

    def _kernel(self):
        return kernel_function(self.kernel, self.gamma, self.degree, self.coef0)

    def fit(self, X, y) -> "SVC":
        """Solve the dual by SMO from ``alpha = 0``; returns ``self``."""
        X = check_X(X)
        y_pm = self._encode(y, X.shape[0])
        K = self._kernel()(X)
        C, tol = float(self.C), float(self.tol)
        if self.selection == "max_violating":
            alphas, u, n_iter, converged = _smo_max_violating(K, y_pm, C, tol, self.max_iter)
        else:
            alphas, u, n_iter, converged = _smo_random(K, y_pm, C, tol, self.max_passes,
                                                       self.seed, self.max_iter)
        if not converged:
            warnings.warn(f"SMO stopped after {n_iter} iterations without meeting "
                          f"tol={tol}", RuntimeWarning, stacklevel=2)
        support = np.flatnonzero(alphas > 0)
        self.alphas_ = alphas
        self.support_ = support
        self.support_vectors_ = X[support]
        self.dual_coef_ = alphas[support] * y_pm[support]
        self.intercept_ = _intercept(alphas, y_pm, u, C)
        self.dual_objective_ = dual_objective(alphas, y_pm, K)
        self.n_iter_ = n_iter
        self.converged_ = converged
        self.n_features_in_ = X.shape[1]
        return self

    @property
    def coef_(self) -> Array:
        """``w = sum_i alpha_i y_i x_i`` (notes 6.10); linear kernel only."""
        if self.kernel != "linear":
            raise AttributeError("coef_ is only defined for kernel='linear'")
        self._check_fitted()
        return self.dual_coef_ @ self.support_vectors_

    def _decision(self, X: Array) -> Array:
        # (6.15): only the support vectors have alpha_i > 0
        return self._kernel()(X, self.support_vectors_) @ self.dual_coef_ + self.intercept_
