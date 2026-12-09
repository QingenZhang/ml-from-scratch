"""First- and second-order optimisers behind one interface.

Every optimiser has ``minimize(objective, w0) -> OptimResult``. An
:class:`Objective` bundles the loss, its gradient and optionally its Hessian.
Each callable takes ``(w, idx)``: ``idx`` is ``None`` for the full data set,
or an index array selecting a minibatch (used only by :class:`SGD`). Losses
should be *averages* over the selected samples so that minibatch and
full-batch values are on the same scale.

``OptimResult.loss_history`` always starts with the loss at ``w0`` and has
one further entry per iteration (per epoch for SGD), always the full-data loss.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional

import numpy as np

Array = np.ndarray
BatchFn = Callable[[Array, Optional[Array]], object]


@dataclass
class Objective:
    """A differentiable objective. See the module docstring for the contract."""

    loss: BatchFn
    grad: BatchFn
    hess: Optional[BatchFn] = None
    n_samples: Optional[int] = None
    """Number of samples; required by :class:`SGD` to draw minibatches."""

    @classmethod
    def from_functions(
        cls,
        loss: Callable[[Array], float],
        grad: Callable[[Array], Array],
        hess: Optional[Callable[[Array], Array]] = None,
    ) -> "Objective":
        """Wrap plain full-batch functions ``f(w)`` that ignore minibatches."""
        return cls(
            loss=lambda w, idx=None: loss(w),
            grad=lambda w, idx=None: grad(w),
            hess=None if hess is None else (lambda w, idx=None: hess(w)),
        )


@dataclass
class OptimResult:
    x: Array
    loss_history: Array
    n_iter: int
    converged: bool


def _loss(obj: Objective, w: Array, idx=None) -> float:
    value = float(obj.loss(w, idx))
    if not np.isfinite(value):
        raise FloatingPointError(
            f"loss became {value}; the step size is probably too large"
        )
    return value


def _backtrack(obj, w, f_w, g, direction, step, shrink, c):
    """Armijo backtracking: shrink ``step`` until sufficient decrease holds.

    Returns ``(step, f_new)``, or ``(0.0, f_w)`` if no decrease was found.
    Non-finite trial losses count as failures, so a bold first step that
    overflows is simply shrunk. A strict decrease is also required: near the
    optimum the true decrease drops below float round-off, the trial loss
    rounds to exactly ``f_w``, and accepting it would let the optimiser crawl
    on with vanishing steps instead of stopping.
    """
    slope = float(np.vdot(g, direction))  # negative for a descent direction
    for _ in range(60):
        f_new = float(obj.loss(w + step * direction, None))
        if np.isfinite(f_new) and f_new < f_w and f_new <= f_w + c * step * slope:
            return step, f_new
        step *= shrink
    return 0.0, f_w


class GradientDescent:
    """Full-batch gradient descent, ``w <- w - lr * grad(w)``.

    With ``line_search=True`` each step starts at ``lr`` and is shrunk by
    Armijo backtracking, which guarantees the loss never increases.
    Stops when ``||grad|| <= tol``. With line search, a gradient norm much
    below ``sqrt(machine_eps * |f|)`` is not reachable, because the loss can
    no longer tell a better point from a worse one; the run then stops with
    ``converged=False``.
    """

    def __init__(
        self,
        lr: float = 0.1,
        max_iter: int = 1000,
        tol: float = 1e-8,
        line_search: bool = False,
        shrink: float = 0.5,
        armijo_c: float = 1e-4,
    ):
        self.lr = lr
        self.max_iter = max_iter
        self.tol = tol
        self.line_search = line_search
        self.shrink = shrink
        self.armijo_c = armijo_c

    def minimize(self, objective: Objective, w0: Array) -> OptimResult:
        w = np.array(w0, dtype=float)
        f_w = _loss(objective, w)
        history = [f_w]
        for it in range(1, self.max_iter + 1):
            g = np.asarray(objective.grad(w, None), dtype=float)
            if np.linalg.norm(g) <= self.tol:
                return OptimResult(w, np.array(history), it - 1, True)
            if self.line_search:
                step, f_w = _backtrack(objective, w, f_w, g, -g, self.lr,
                                       self.shrink, self.armijo_c)
                if step == 0.0:  # no decrease possible at machine precision
                    return OptimResult(w, np.array(history), it - 1, False)
                w = w - step * g
            else:
                w = w - self.lr * g
                f_w = _loss(objective, w)
            history.append(f_w)
        g = np.asarray(objective.grad(w, None), dtype=float)
        converged = bool(np.linalg.norm(g) <= self.tol)
        return OptimResult(w, np.array(history), self.max_iter, converged)


class SGD:
    """Minibatch stochastic gradient descent with (heavy-ball) momentum.

        v <- momentum * v - lr * grad_batch(w)
        w <- w + v

    ``nesterov=True`` evaluates the gradient at the look-ahead point
    ``w + momentum * v`` instead. One entry of ``loss_history`` per epoch.
    SGD has no stopping test, so ``converged`` is always ``False``.
    """

    def __init__(
        self,
        lr: float = 0.01,
        momentum: float = 0.9,
        batch_size: int = 32,
        n_epochs: int = 10,
        shuffle: bool = True,
        nesterov: bool = False,
        seed: Optional[int] = 0,
    ):
        if not 0.0 <= momentum < 1.0:
            raise ValueError("momentum must be in [0, 1)")
        self.lr = lr
        self.momentum = momentum
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.shuffle = shuffle
        self.nesterov = nesterov
        self.seed = seed

    def minimize(self, objective: Objective, w0: Array) -> OptimResult:
        n = objective.n_samples
        if n is None:
            raise ValueError("SGD needs Objective.n_samples to draw minibatches")
        rng = np.random.default_rng(self.seed)
        w = np.array(w0, dtype=float)
        v = np.zeros_like(w)
        history = [_loss(objective, w)]
        order = np.arange(n)
        for _ in range(self.n_epochs):
            if self.shuffle:
                rng.shuffle(order)
            for start in range(0, n, self.batch_size):
                idx = order[start:start + self.batch_size]
                at = w + self.momentum * v if self.nesterov else w
                g = np.asarray(objective.grad(at, idx), dtype=float)
                v = self.momentum * v - self.lr * g
                w = w + v
            history.append(_loss(objective, w))
        return OptimResult(w, np.array(history), self.n_epochs, False)


class Newton:
    """Damped Newton's method.

    Solves ``(H + mu I) d = -g`` by Cholesky factorisation, with ``mu``
    starting at ``ridge`` and raised until ``H + mu I`` is positive definite,
    so ``d`` is always a descent direction. With ``line_search=True`` the
    step length starts at 1 and is shrunk by Armijo backtracking.
    Stops when the Newton decrement ``sqrt(-g.d)`` falls below ``tol``.
    Parameters must be a vector; the Hessian is ``(p, p)``.
    """

    def __init__(
        self,
        max_iter: int = 50,
        tol: float = 1e-10,
        line_search: bool = True,
        ridge: float = 0.0,
        shrink: float = 0.5,
        armijo_c: float = 1e-4,
    ):
        self.max_iter = max_iter
        self.tol = tol
        self.line_search = line_search
        self.ridge = ridge
        self.shrink = shrink
        self.armijo_c = armijo_c

    def _direction(self, H: Array, g: Array) -> Array:
        p = g.size
        scale = max(np.abs(np.diag(H)).max(), 1.0)
        mu = self.ridge
        for _ in range(60):
            try:
                L = np.linalg.cholesky(H + mu * np.eye(p))
            except np.linalg.LinAlgError:
                mu = max(2.0 * mu, 1e-10 * scale)
                continue
            y = np.linalg.solve(L, -g)  # forward substitution, L y = -g
            return np.linalg.solve(L.T, y)  # back substitution, L^T d = y
        raise np.linalg.LinAlgError("could not make the Hessian positive definite")

    def minimize(self, objective: Objective, w0: Array) -> OptimResult:
        if objective.hess is None:
            raise ValueError("Newton needs Objective.hess")
        w = np.array(w0, dtype=float)
        if w.ndim != 1:
            raise ValueError("Newton expects a parameter vector")
        f_w = _loss(objective, w)
        history = [f_w]
        for it in range(1, self.max_iter + 1):
            g = np.asarray(objective.grad(w, None), dtype=float)
            H = np.asarray(objective.hess(w, None), dtype=float)
            d = self._direction(H, g)
            decrement_sq = float(-np.vdot(g, d))
            if np.sqrt(max(decrement_sq, 0.0)) <= self.tol:
                return OptimResult(w, np.array(history), it - 1, True)
            if self.line_search:
                step, f_w = _backtrack(objective, w, f_w, g, d, 1.0,
                                       self.shrink, self.armijo_c)
                if step == 0.0:
                    return OptimResult(w, np.array(history), it - 1, False)
                w = w + step * d
            else:
                w = w + d
                f_w = _loss(objective, w)
            history.append(f_w)
        return OptimResult(w, np.array(history), self.max_iter, False)
