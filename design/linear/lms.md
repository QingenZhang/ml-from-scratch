# `mlfs/linear/lms.py`

Status: Walkthrough done
Module: 1, linear regression
Derivation: `notes/linear.md` (notes 1.1, the LMS algorithm)

## Purpose

Least squares fitted iteratively, by the LMS (Widrow-Hoff) update rule of
notes 1.1, in its two forms:

- **batch gradient descent**: every step uses all `n` examples;
- **stochastic gradient descent**: every step uses one example (or a small
  minibatch), which is the LMS rule exactly as the notes write it.

Both are thin wrappers around the shared optimisers in `mlfs.core.optim`.
This file's job is only to describe the least-squares loss as an
`Objective` and to turn the optimiser's result into a fitted model. The
closed-form solvers in `ols.py` give the answer these iterations should
approach, so the two files check each other.

Callers: `tests/test_lms.py` and the Module 1 understanding gate (the
"predict" step: what happens to batch GD when the learning rate passes
`2/L`).

Out of scope: learning-rate schedules, early stopping on validation data,
feature scaling, and penalties (ridge and lasso have their own files).

**Warning: centre or standardise the features first.** The intercept is
fitted through a column of ones, as in the notes. If the features have a
large mean, that column is nearly parallel to them and the problem becomes
badly conditioned: the largest eigenvalue `L` of `AᵀA/n` grows to roughly
`1 + p·mean²`. Batch GD with a fixed step converges only for `lr < 2/L`, so
the default `lr = 0.1` diverges (with `FloatingPointError`) once features
have a mean of about 3. Either centre the features, or pass
`line_search=True`. The closed-form models avoid this by centring
internally.

## Structures

### Notation

| Code | Notes (1.1) | Meaning |
|---|---|---|
| `theta` (θ in this doc) | `θ` | Parameters, with `θ₀` the intercept |
| `add_intercept(X)` | `x₀ = 1` | The ones column |
| `p` | `d` | Number of features |
| `lr` (batch) | `α · n` | The notes sum over examples, the code averages, so `α = lr / n` |
| `lr` (stochastic, `batch_size=1`) | `α` | Identical update |
| `loss_history_` | `J(θ)` divided by `n` | Averaged loss |

### Public interface

```python
def squared_loss_objective(X, y) -> Objective     # X already includes any intercept column

class LMSRegressor(LinearModel):
    def __init__(self, solver="batch", lr=0.1, fit_intercept=True,
                 max_iter=1000, tol=1e-8, line_search=False,   # batch only
                 batch_size=1, n_epochs=50, momentum=0.0,       # stochastic only
                 shuffle=True, seed=0): ...
    def fit(self, X, y, theta0=None) -> "LMSRegressor": ...
```

### Class and function reference

#### `squared_loss_objective(X, y)`

Builds the least-squares loss `J(θ) = ½·mean((Xθ − y)²)` as an
`mlfs.core.optim.Objective`, so any optimiser in `optim` can minimise it.
It is public so the tests can run the gradient check on exactly the
function the model optimises.

- **Arguments:** `X`, `(n, d)`, the design matrix as the optimiser should
  see it (with a leading column of ones if an intercept is wanted); `y`,
  `(n,)`.
- **Returns:** an `Objective` with
  - `loss(θ, idx)`: `½·mean((X[idx]θ − y[idx])²)`;
  - `grad(θ, idx)`: `X[idx]ᵀ(X[idx]θ − y[idx]) / |idx|`;
  - `hess(θ, idx)`: `X[idx]ᵀX[idx] / |idx|`, constant in θ (so `Newton`
    solves the problem in one step);
  - `n_samples = n`.

  `idx=None` means all rows, per the `optim` contract. Every function
  slices by `idx`, so SGD really does see minibatches (the caution at the
  end of `design/core/optim.md`).
- **Raises:** `ValueError` on mismatched shapes.

#### `LMSRegressor` (class)

Linear regression fitted by the LMS rule. With `solver="batch"` it runs
`optim.GradientDescent`; with `solver="stochastic"` it runs `optim.SGD`.

The intercept follows the notes: with `fit_intercept=True`, a column of ones
is prepended so that `θ₀` is the intercept and `θ₁..θ_p` the slope. (The
closed-form models centre the data instead; both give the same fitted line.)

Because the loss is an average rather than the notes' sum `½·Σ`, the batch
update is `θ ← θ − (lr/n)·Σ (h(x⁽ⁱ⁾) − y⁽ⁱ⁾) x⁽ⁱ⁾`: the notes' `α` equals
`lr/n`. With `batch_size=1` the stochastic update is
`θ ← θ + lr·(y⁽ⁱ⁾ − h(x⁽ⁱ⁾)) x⁽ⁱ⁾`, the notes' LMS rule with `α = lr`.

- `__init__(...)`:
  - `solver`: `"batch"` or `"stochastic"`; anything else raises
    `ValueError`.
  - `lr`: the step size (the first trial step when `line_search=True`).
  - `fit_intercept`: whether to prepend the column of ones.
  - `max_iter`, `tol`, `line_search`: passed to `GradientDescent`; used only
    by the batch solver.
  - `batch_size`, `n_epochs`, `momentum`, `shuffle`, `seed`: passed to
    `SGD`; used only by the stochastic solver. The defaults (`batch_size=1`,
    `momentum=0.0`) give the plain LMS rule of the notes.
- `fit(X, y, theta0=None)`: builds the objective, runs the optimiser from
  `theta0` (zeros by default, length `p + 1` with an intercept, else `p`),
  and stores the fitted attributes below. Returns `self`. Raises
  `FloatingPointError` (from `optim`) if the loss diverges, which is what a
  too-large `lr` does, and `ValueError` if `theta0` has the wrong length.
- `predict(X)`, `score(X, y)`: inherited from `base.LinearModel`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `LMSRegressor._make_optimiser()` | Builds the `GradientDescent` or `SGD` instance from the constructor arguments |

### Classes and data structures

Fitted attributes of `LMSRegressor`:

| Field | Type | Meaning |
|---|---|---|
| `coef_` | `(p,)` float | Slope, `θ₁..θ_p` |
| `intercept_` | float | `θ₀`, or `0.0` without an intercept |
| `loss_history_` | `(k + 1,)` float | `OptimResult.loss_history`: the full-data loss at `θ0`, then after each iteration (batch) or each epoch (stochastic) |
| `n_iter_` | int | Iterations (batch) or epochs (stochastic) actually run |
| `converged_` | bool | Whether the batch stopping test was met; always `False` for stochastic, as in `optim.SGD` |

### Contracts

- Losses are averages, as everywhere in `optim`, so `lr` does not need to
  change with `n` or with the batch size.
- `X`, `y` and `theta0` are never modified.
- Divergence is loud: a non-finite loss raises `FloatingPointError`
  rather than returning NaN coefficients.
- Results are reproducible: the stochastic solver's shuffling uses
  `seed`.

### Dependencies

NumPy; `mlfs.core.optim` (`Objective`, `GradientDescent`, `SGD`);
`mlfs.linear.base` (`LinearModel` for `predict` and `score`) and
`mlfs.core.validation` (`check_Xy`, `add_intercept` for the ones column). It does not import `ols.py`. Used by the tests
and the understanding gate; no later module depends on it (Module 2's GLMs
build their own objectives in the same pattern).

## Tests

`tests/test_lms.py`, on the shared well-conditioned data from
`tests/test_ols.py` (unit-scale features, so the defaults converge).

1. **Gradient check.** `squared_loss_objective(X, y).grad` passes
   `check_grad` against `.loss` at a random θ, both for the full data
   (`idx=None`) and for a fixed minibatch `idx`. Its `hess` equals
   `XᵀX/n`.
2. **Agreement with the closed form and scikit-learn.** The stated
   looser tolerances for LMS:
   - batch GD (`lr=0.5`, `tol=1e-10`) converges, and `coef_` and
     `intercept_` match `sklearn.linear_model.LinearRegression` to
     `atol=1e-6`;
   - stochastic GD (`batch_size=1`, `lr=0.01`, `n_epochs=50`) gets
     within `atol=2e-2` of the scikit-learn coefficients, and its final
     loss is within 20% of the OLS loss. It does not converge exactly: with
     a fixed step it keeps bouncing around the optimum, at a distance that
     shrinks with `lr`.

   These tolerances are a first estimate; if implementation shows they need
   to move, the change and the reason go in "Changes from the design".
3. **Invariants.**
   - Batch GD with a fixed `lr` below `2/L` (L the largest eigenvalue of
     `XᵀX/n` for the design with the ones column) has a non-increasing
     `loss_history_`.
   - The same run with `lr` set to `2.1/L` raises `FloatingPointError`:
     the step-size bound from the convergence argument, made visible.
   - `Newton` on `squared_loss_objective` reaches the OLS solution in one
     step (the loss is exactly quadratic).
   - Smaller `lr` gives a stochastic solution closer to OLS (compare
     `lr=0.02` with `lr=0.002` at a fixed epoch budget large enough for
     both).
4. **Uncentred features.** With features shifted to mean 3, the default
   `lr` exceeds `2/L` and `fit` raises `FloatingPointError`; the same data
   fit with `line_search=True`, or after centring, matches OLS.
5. **Behaviour.** Two stochastic fits with the same `seed` give identical
   coefficients; `fit_intercept=False` on data with a zero intercept
   matches OLS without an intercept; an unknown `solver` and a wrong-length
   `theta0` raise `ValueError`; inputs are not modified.

## Code walkthrough

### `squared_loss_objective`

```python
def rows(idx):
    return (X, y) if idx is None else (X[idx], y[idx])

loss = 0.5 * r @ r / len(yb)                  # r = Xb θ − yb
grad = Xb.T @ (Xb @ θ − yb) / len(yb)
hess = Xb.T @ Xb / len(Xb)
```

`rows` applies the `optim` contract in one place: `idx=None` means all
rows, otherwise only the minibatch. All three functions divide by the batch
size, so they are averages and a minibatch value is on the same scale as
the full-data value. The gradient `Xᵀ(Xθ − y)/n` is the notes'
`Σ (h(x⁽ⁱ⁾) − y⁽ⁱ⁾) x⁽ⁱ⁾` divided by `n`. The Hessian does not depend on
θ, because the loss is exactly quadratic.

### The ones column (`core.validation.add_intercept`)

`fit` prepends a column of ones with `core.validation.add_intercept`, the notes'
`x₀ = 1`, so that `θ₀` is the intercept and the same update rule fits it.

### `LMSRegressor.fit`

1. Check shapes and build the design `A` (with or without the ones
   column).
2. Start from `theta0`, or zeros of length `p + 1` (or `p`).
3. `_make_optimiser` builds either
   `GradientDescent(lr, max_iter, tol, line_search)` or
   `SGD(lr, momentum, batch_size, n_epochs, shuffle, seed)`.
4. Run `minimize` on `squared_loss_objective(A, y)`, then split θ into
   `intercept_ = θ[0]` and `coef_ = θ[1:]`, and copy the loss history,
   iteration count and convergence flag from the `OptimResult`.

All the iteration happens in `mlfs.core.optim`, so this file only describes
the problem. With the defaults for the stochastic solver (`batch_size=1`,
`momentum=0`), each `SGD` step is

  `θ ← θ − lr · x⁽ⁱ⁾ (θᵀx⁽ⁱ⁾ − y⁽ⁱ⁾)`,

which is the notes' LMS rule with `α = lr`.

### What the tests show

- **The step-size bound.** Batch GD on a quadratic multiplies the error
  along each eigenvector of `AᵀA/n` by `1 − lr·λ`. With `lr = 1.9/L` every
  factor has magnitude below 1 and the loss falls monotonically. With
  `lr = 2.1/L` the top factor is `−1.1`, so that component doubles in about
  7 steps, and the loss overflows to inf, which `optim` turns into a
  `FloatingPointError`.
- **SGD's noise floor.** With a fixed step, SGD does not converge. It ends
  up in a cloud around the optimum whose size shrinks with `lr`: 200 epochs
  at `lr = 0.002` end closer to OLS than at `lr = 0.02`.
- **Newton.** The loss is exactly quadratic, so one Newton step lands on
  the OLS solution (`n_iter == 1`).

### Changes from the design

The ones-column helper (`_design`) and the base class moved to `base.py`
(12 Dec 2026), so this file no longer imports `ols.py`. Otherwise no
changes to the interface. The "smaller step gets closer" test uses 200 epochs
for both runs, so that the slower run has time to reach its noise floor.
