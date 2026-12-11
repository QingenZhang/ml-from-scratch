"""Numerically stable building blocks shared across modules.

Two families:

* **Log-space helpers** (``logsumexp``, ``sigmoid``, ``log_sigmoid``,
  ``softmax``, ``log_softmax``). Each shifts or splits its input so that
  ``exp`` is only ever called on non-positive numbers, which cannot overflow.
* **Cholesky solves** (``cholesky``, ``solve_triangular``, ``cho_solve``,
  ``cholesky_solve``) for symmetric positive definite systems ``A x = b``.
  Factorise ``A = L L^T`` once, then do two triangular solves; never form
  ``inv(A)``.
"""

from __future__ import annotations

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------- log space


def logsumexp(a, axis=None, keepdims: bool = False):
    """``log(sum(exp(a), axis))`` without overflow.

    Uses ``log sum exp(a) = m + log sum exp(a - m)`` with ``m = max(a)``, so
    the largest term becomes ``exp(0) = 1``. If every entry along ``axis`` is
    ``-inf`` the result is ``-inf``.
    """
    a = np.asarray(a, dtype=float)
    m = np.max(a, axis=axis, keepdims=True)
    m = np.where(np.isfinite(m), m, 0.0)  # all -inf (or +inf) slices: no shift
    with np.errstate(divide="ignore"):  # log(0) = -inf is the right answer
        out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
    if not keepdims:
        out = np.squeeze(out, axis=axis) if axis is not None else out.reshape(())
    return out[()] if out.ndim == 0 else out


def sigmoid(z) -> Array:
    """Logistic function ``1 / (1 + exp(-z))`` without overflow.

    For ``z >= 0`` use ``1 / (1 + exp(-z))``; for ``z < 0`` use the
    equivalent ``exp(z) / (1 + exp(z))``. Either way ``exp`` only sees
    ``-|z|``.
    """
    z = np.asarray(z, dtype=float)
    e = np.exp(-np.abs(z))  # in (0, 1], never overflows
    return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))


def log_sigmoid(z) -> Array:
    """``log(sigmoid(z)) = -log(1 + exp(-z))``, accurate for large ``|z|``."""
    z = np.asarray(z, dtype=float)
    return -np.logaddexp(0.0, -z)


def log_softmax(z, axis: int = -1) -> Array:
    """``z - logsumexp(z)`` along ``axis``: log-probabilities from logits."""
    z = np.asarray(z, dtype=float)
    return z - logsumexp(z, axis=axis, keepdims=True)


def softmax(z, axis: int = -1) -> Array:
    """Probabilities ``exp(z) / sum(exp(z))`` along ``axis``, shift-invariant."""
    z = np.asarray(z, dtype=float)
    e = np.exp(z - np.max(z, axis=axis, keepdims=True))
    return e / np.sum(e, axis=axis, keepdims=True)


# ---------------------------------------------------------- Cholesky solves


def cholesky(A, jitter: float = 0.0) -> Array:
    """Lower-triangular ``L`` with ``L @ L.T == A + jitter * I``.

    Raises ``np.linalg.LinAlgError`` if that matrix is not positive definite.
    A small ``jitter`` (say 1e-10 times the diagonal scale) rescues Gram
    matrices that are positive semi-definite only up to round-off.
    """
    A = np.asarray(A, dtype=float)
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError(f"A must be square, got shape {A.shape}")
    if jitter:
        A = A + jitter * np.eye(A.shape[0])
    return np.linalg.cholesky(A)


def solve_triangular(T, b, lower: bool = True) -> Array:
    """Solve ``T x = b`` for triangular ``T`` by substitution, O(n^2).

    ``lower=True`` is forward substitution (row 0 first), ``lower=False``
    back substitution (last row first). ``b`` may be ``(n,)`` or ``(n, k)``;
    each step is vectorised over the ``k`` right-hand sides.
    """
    T = np.asarray(T, dtype=float)
    x = np.array(b, dtype=float)  # copy; overwritten row by row
    n = T.shape[0]
    if T.shape != (n, n) or x.shape[0] != n:
        raise ValueError(f"shapes {T.shape} and {x.shape} do not match")
    rows = range(n) if lower else range(n - 1, -1, -1)
    for i in rows:
        # x[i] = (b[i] - sum_{j solved} T[i, j] x[j]) / T[i, i]
        solved = slice(0, i) if lower else slice(i + 1, n)
        x[i] = (x[i] - T[i, solved] @ x[solved]) / T[i, i]
    return x


def cho_solve(L, b) -> Array:
    """Solve ``A x = b`` given the Cholesky factor ``L`` of ``A``.

    ``A x = L (L^T x) = b``: first ``L y = b`` (forward), then
    ``L^T x = y`` (back). Reuse one ``L`` for many right-hand sides.
    """
    L = np.asarray(L, dtype=float)
    y = solve_triangular(L, b, lower=True)
    return solve_triangular(L.T, y, lower=False)


def cholesky_solve(A, b, jitter: float = 0.0) -> Array:
    """Solve the symmetric positive definite system ``(A + jitter I) x = b``."""
    return cho_solve(cholesky(A, jitter=jitter), b)
