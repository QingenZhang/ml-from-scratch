"""Numerical gradient checking by central differences.

The central difference

    df/dx_i ~ (f(x + eps e_i) - f(x - eps e_i)) / (2 eps)

has truncation error O(eps^2) and round-off error O(machine_eps / eps), so
eps ~ 1e-6 in float64 gives roughly 1e-10 absolute accuracy on well-scaled
functions. The comparison is reported as a relative error

    ||g_num - g_ana|| / max(||g_num|| + ||g_ana||, tiny)

which is scale-free: below 1e-7 is a pass, around 1e-4 usually means a bug
in a term, and near 1 means the gradient is wrong altogether.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Mapping

import numpy as np

_TINY = 1e-300


@dataclass
class GradCheckResult:
    """Outcome of comparing an analytic gradient with a numerical one."""

    rel_error: float
    passed: bool
    numeric: np.ndarray
    analytic: np.ndarray
    worst_index: tuple
    """Index of the entry with the largest absolute disagreement."""

    def __bool__(self) -> bool:
        return self.passed

    def __repr__(self) -> str:
        status = "passed" if self.passed else "FAILED"
        return (
            f"GradCheckResult({status}, rel_error={self.rel_error:.3e}, "
            f"worst_index={self.worst_index})"
        )


def numerical_grad(
    f: Callable[[np.ndarray], float], x: np.ndarray, eps: float = 1e-6
) -> np.ndarray:
    """Central-difference gradient of a scalar function ``f`` at ``x``.

    ``x`` may have any shape; the result has the same shape. ``x`` itself
    is not modified.
    """
    x = np.array(x, dtype=float, order="C")  # reshape(-1) must share storage
    grad = np.empty_like(x)
    flat_x = x.reshape(-1)
    flat_g = grad.reshape(-1)
    for i in range(flat_x.size):
        orig = flat_x[i]
        flat_x[i] = orig + eps
        f_plus = float(f(x))
        flat_x[i] = orig - eps
        f_minus = float(f(x))
        flat_x[i] = orig
        flat_g[i] = (f_plus - f_minus) / (2.0 * eps)
    return grad


def rel_error(a: np.ndarray, b: np.ndarray) -> float:
    """Scale-free distance ``||a - b|| / (||a|| + ||b||)``; 0 if both are 0."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    num = np.linalg.norm(a - b)
    den = np.linalg.norm(a) + np.linalg.norm(b)
    return float(num / max(den, _TINY))


def check_grad(
    f: Callable[[np.ndarray], float],
    grad: Callable[[np.ndarray], np.ndarray],
    x: np.ndarray,
    eps: float = 1e-6,
    tol: float = 1e-7,
) -> GradCheckResult:
    """Compare ``grad(x)`` with the central-difference gradient of ``f``.

    Returns a :class:`GradCheckResult`, which is truthy when the relative
    error is at most ``tol``, so ``assert check_grad(f, g, x)`` works in tests.
    """
    x = np.asarray(x, dtype=float)
    analytic = np.asarray(grad(x.copy()), dtype=float)
    if analytic.shape != x.shape:
        raise ValueError(
            f"grad returned shape {analytic.shape}, expected {x.shape}"
        )
    numeric = numerical_grad(f, x, eps=eps)
    err = rel_error(numeric, analytic)
    worst = np.unravel_index(np.argmax(np.abs(numeric - analytic)), x.shape)
    return GradCheckResult(
        rel_error=err,
        passed=bool(err <= tol),
        numeric=numeric,
        analytic=analytic,
        worst_index=tuple(int(i) for i in worst),
    )


def check_grads(
    loss: Callable[[Mapping[str, np.ndarray]], float],
    grads: Callable[[Mapping[str, np.ndarray]], Mapping[str, np.ndarray]],
    params: Mapping[str, np.ndarray],
    eps: float = 1e-6,
    tol: float = 1e-7,
) -> dict[str, GradCheckResult]:
    """Check the gradient of every named parameter array separately.

    For models with several parameter arrays, such as an MLP with
    ``{"W1", "b1", "W2", "b2"}``: ``loss(params)`` returns a scalar and
    ``grads(params)`` returns a dict with one gradient per key. Each array is
    perturbed while the others are held fixed. ``params`` is not modified.
    """
    params = {k: np.array(v, dtype=float) for k, v in params.items()}
    analytic_all = grads({k: v.copy() for k, v in params.items()})
    missing = set(params) - set(analytic_all)
    if missing:
        raise KeyError(f"grads() returned no gradient for {sorted(missing)}")

    results = {}
    for name in params:

        def f_name(value, name=name):
            trial = dict(params)
            trial[name] = value
            return loss(trial)

        results[name] = check_grad(
            f_name, lambda _x, name=name: analytic_all[name], params[name],
            eps=eps, tol=tol,
        )
    return results
