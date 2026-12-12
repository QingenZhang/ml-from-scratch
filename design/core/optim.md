# `mlfs/core/optim.py`

Status: Walkthrough done (design backfilled after implementation)
Module: 0, shared utilities
Used by: modules 1 (LMS: batch gradient descent and SGD), 2 (GLMs:
gradient descent, then Newton/IRLS) and 5 (neural network: SGD with momentum), and any later module that minimises a smooth loss

## Purpose

First- and second-order optimisers behind one interface, so a model only has
to describe its loss once and can then be fitted by gradient descent, SGD or
Newton's method, and the three compared on iteration count and loss history.

Out of scope: adaptive methods (Adam, RMSProp), quasi-Newton (L-BFGS),
constraints and proximal steps (lasso uses its own coordinate descent),
learning-rate schedules, and early stopping on validation loss.

## Structures

### Public interface

```python
Objective(loss, grad, hess=None, n_samples=None)
Objective.from_functions(loss, grad, hess=None) -> Objective

GradientDescent(lr=0.1, max_iter=1000, tol=1e-8, line_search=False,
                shrink=0.5, armijo_c=1e-4)
SGD(lr=0.01, momentum=0.9, batch_size=32, n_epochs=10, shuffle=True,
    nesterov=False, seed=0)
Newton(max_iter=50, tol=1e-10, line_search=True, ridge=0.0,
       shrink=0.5, armijo_c=1e-4)

optimiser.minimize(objective, w0) -> OptimResult
```

### Class and function reference

#### `Objective` (dataclass)

The thing being minimised: a loss, its gradient and optionally its Hessian,
each a function of `(w, idx)`. A model builds one of these once and can then
hand it to any optimiser. Fields are listed in the table below.

- `from_functions(loss, grad, hess=None)` (class method): builds an
  `Objective` from plain full-batch functions `f(w)` by wrapping each to
  accept and ignore `idx`. `n_samples` stays `None`, so SGD refuses it.

#### `OptimResult` (dataclass)

What every optimiser returns: the final parameters, the loss history, the
iteration count and whether the stopping test was met. Fields are listed in
the table below.

#### `GradientDescent` (class)

Full-batch gradient descent, `w ← w − lr · ∇f(w)`, optionally with Armijo
backtracking so the loss never increases.

- `__init__(lr=0.1, max_iter=1000, tol=1e-8, line_search=False,
  shrink=0.5, armijo_c=1e-4)`: `lr` is the step (the first trial step with
  line search); `tol` is the gradient norm that counts as converged;
  `shrink` and `armijo_c` tune the line search.
- `minimize(objective, w0)`: runs from `w0` until `‖∇f‖ ≤ tol`, the line
  search can make no more progress, or `max_iter`. Returns an
  `OptimResult`. Raises `FloatingPointError` if the loss becomes NaN or
  inf (a failed line-search trial just shrinks the step instead).

#### `SGD` (class)

Minibatch stochastic gradient descent with heavy-ball or Nesterov momentum.
For large data sets, where a full gradient per step is too expensive.

- `__init__(lr=0.01, momentum=0.9, batch_size=32, n_epochs=10,
  shuffle=True, nesterov=False, seed=0)`: `momentum` must be in [0, 1);
  `seed` makes the minibatch order reproducible. Raises `ValueError` for a
  bad `momentum`.
- `minimize(objective, w0)`: runs `n_epochs` passes over shuffled
  minibatches. Returns an `OptimResult` with one loss per epoch and
  `converged=False`. Raises `ValueError` if `objective.n_samples` is unset.

#### `Newton` (class)

Damped Newton's method: each step solves `(H + μI) d = −g`, raising `μ`
until the matrix is positive definite, then line-searches along `d`. Few,
expensive steps; for small parameter vectors such as GLMs.

- `__init__(max_iter=50, tol=1e-10, line_search=True, ridge=0.0,
  shrink=0.5, armijo_c=1e-4)`: `tol` applies to the Newton decrement;
  `ridge` is the starting damping `μ`.
- `minimize(objective, w0)`: runs until the Newton decrement is at most
  `tol`, the line search fails, or `max_iter`. Returns an `OptimResult`.
  Raises `ValueError` if `objective.hess` is unset or `w0` is not a vector.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_loss(obj, w, idx)` | Evaluates the loss and raises `FloatingPointError` if it is not finite |
| `_backtrack(obj, w, f_w, g, direction, step, shrink, c)` | Armijo backtracking: shrinks `step` until the loss decreases enough; returns `(step, new_loss)`, or `(0.0, f_w)` if it cannot |
| `Newton._direction(H, g)` | Damped Newton direction: finds the smallest `μ` for which `H + μI` has a Cholesky factor, then solves with `numerics.cho_solve` |

### `Objective` (dataclass)

A bundle of **functions**, not methods. That is why `objective.loss(w, idx)`
works even though no `loss` method is defined: it calls the function stored
in that field.

| Field | Type | Meaning |
|---|---|---|
| `loss` | `(w, idx) -> float` | Average loss over the selected samples |
| `grad` | `(w, idx) -> array` | Gradient, same shape as `w` |
| `hess` | `(w, idx) -> (p, p) array` or `None` | Required by `Newton` only |
| `n_samples` | `int` or `None` | Required by `SGD` only, to draw minibatches |

**The `(w, idx)` contract.** `idx=None` means "use all the data". An index
array means "use only these rows" (a minibatch, used only by SGD). Losses are
**averages**, not sums, so a 32-sample batch and the full data set give values
on the same scale, which keeps the learning rate independent of batch size.

`from_functions` is an alternative constructor (a `@classmethod`) for plain
`f(w)` functions: it wraps each in a lambda that accepts `idx` and ignores it.
`n_samples` stays `None`, so SGD refuses such an objective, which is the safe
behaviour.

### `OptimResult` (dataclass)

| Field | Type | Meaning |
|---|---|---|
| `x` | `ndarray` | Final parameters |
| `loss_history` | `ndarray` | Full-data loss at `w0`, then one entry per iteration (per epoch for SGD) |
| `n_iter` | `int` | Iterations (epochs for SGD) actually taken |
| `converged` | `bool` | Whether the stopping test was met; always `False` for SGD |

### Contracts

- `w0` is never modified; each optimiser starts from a float copy.
- A non-finite loss raises `FloatingPointError` (outside the line search,
  where it just counts as a failed trial step).
- `SGD` raises `ValueError` without `n_samples`, or if momentum is outside
  [0, 1). `Newton` raises `ValueError` without `hess` or if `w0` is not a
  vector.

### Dependencies

NumPy, and `mlfs.core.numerics.cho_solve` for Newton's triangular solves.

## Tests

`tests/test_optim.py`: GD solves a quadratic; line search rescues a step size
that would diverge; line search stops at the precision limit instead of
crawling; Newton solves a quadratic in one step; Newton on logistic regression
matches scikit-learn; GD needs more iterations than Newton on an
ill-conditioned problem; Newton handles the indefinite Hessian of Rosenbrock;
SGD (with and without Nesterov) approaches the least-squares solution;
momentum speeds up SGD; SGD is reproducible with a seed; missing pieces raise;
and `w0` is not modified.

## Code walkthrough

### Shared helpers

**`_loss`** evaluates the full or minibatch loss and raises
`FloatingPointError` if it is NaN or inf, the classic symptom of a learning
rate that is too large.

**`_backtrack`: Armijo backtracking**, used by GD and Newton. Given a
direction `d`, try step `t` and accept it only if

  f(w + t·d) ≤ f(w) + c · t · gᵀd

gᵀd is negative for a downhill direction, so this asks for at least a
fraction `c` (1e-4) of the decrease the straight-line approximation promised.
If the check fails, multiply `t` by `shrink` (0.5) and try again. Two extra
conditions:

- A non-finite trial loss counts as a failure, so a bold first step that
  overflows is simply shrunk.
- A **strict** decrease is required. Near the optimum the true decrease drops
  below float round-off, the trial loss rounds to exactly f(w), and Armijo's
  `<=` would accept it, letting the optimiser crawl on with vanishing steps.
  (This was module 0's "what broke"; see the README.)

After 60 halvings it gives up and returns `(0.0, f_w)`, which the callers
treat as "stop".

### `GradientDescent`

```python
g = objective.grad(w, None)
if np.linalg.norm(g) <= self.tol: return ... converged=True
w = w - self.lr * g        # or a backtracked step if line_search=True
```

With a fixed `lr`, GD converges only if `lr < 2/L`, where L is the largest
Hessian eigenvalue. Its speed depends on the condition number (largest
eigenvalue over smallest): long, narrow valleys make it zig-zag. With
`line_search=True` each step starts at `lr` and the loss can never increase.
A gradient norm much below `sqrt(machine_eps · |f|)` cannot be reached by a
line search, so if `_backtrack` returns 0 the run stops with
`converged=False`. After `max_iter`, the gradient is checked one last time to
set `converged`.

### `SGD` with momentum

```python
for epoch:
    shuffle order
    for each batch idx:
        at = w + momentum * v if nesterov else w
        g  = objective.grad(at, idx)
        v  = momentum * v - lr * g
        w  = w + v
```

- A minibatch gradient is an unbiased but noisy estimate of the full
  gradient. It is cheap, so it scales to large n.
- `v` is an exponentially decaying sum of past gradients. In a consistent
  direction the effective step grows to `lr / (1 − momentum)`, 10× at 0.9.
  Across a valley the zig-zags cancel out.
- **Nesterov** takes the gradient at the point momentum is about to carry you
  to, so it can correct before overshooting.
- The random generator is `np.random.default_rng(self.seed)`, so a run is
  reproducible. The last batch of an epoch may be smaller than `batch_size`.
- There is no stopping test: with a fixed `lr` the noisy gradient never
  reaches zero. So `converged` is always `False`, and `loss_history` has one
  full-data loss per epoch.

### `Newton` (damped)

Model the loss locally as a quadratic, f(w+d) ≈ f + gᵀd + ½ dᵀHd, and jump to
its minimum, which solves **H d = −g**. On an exact quadratic that reaches the
optimum in one step, and near any smooth optimum the number of correct digits
roughly doubles each step.

- **`_direction`.** If H is not positive definite (not bowl-shaped), `d` can
  point uphill. So it tries a Cholesky factorisation of `H + mu·I`, starting
  at `mu = ridge`, and on failure sets `mu = max(2·mu, 1e-10·scale)`, where
  `scale` is the largest diagonal entry of H (at least 1). Cholesky exists
  exactly when the matrix is positive definite, so it doubles as the test. It
  then solves with two triangular systems, `L y = −g` then `Lᵀ d = y`, via
  `numerics.cho_solve`. No explicit inverse is ever formed.
- **Stopping: the Newton decrement** λ² = −gᵀd = gᵀH⁻¹g. Half of it estimates
  how far above the minimum you are, measured in the problem's own
  curvature, so it is a better stopping test than ‖g‖. The run stops when
  λ ≤ `tol`.
- The line search starts at `t = 1`, the full Newton step, and only shrinks
  when far from the optimum.

### Trade-off in one line

Newton costs O(p³) per step but needs few steps. GD costs O(p) per step but
needs many on ill-conditioned problems. SGD makes each step cheap in n, at the
price of noise.

### Changes from the design

None at first: this design doc was written after the code, to backfill the
convention. Later, `_direction` switched from two `np.linalg.solve` calls to
the shared `numerics.cho_solve` (see [numerics.md](numerics.md)).

One caution for callers: `logistic()` in `tests/test_optim.py` accepts `idx`
but ignores it. That is fine for Newton, but SGD on it would quietly use the
full batch every step. Objectives meant for SGD must slice their data by
`idx`.
