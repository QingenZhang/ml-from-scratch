# `mlfs/core/gradcheck.py`

Status: Walkthrough done (design backfilled after implementation)
Module: 0, shared utilities
Used by: modules 1 (LMS), 2 (GLMs), 4 (SVM), 5 (neural network: every
module's backward function) and 7 (gradient boosting)

## Purpose

Every gradient in this repo is derived by hand. A wrong gradient does not
crash anything: the optimiser still runs, it just converges slowly or to the
wrong place. This file tests an analytic gradient against the definition of a
derivative, so a bug shows up as a failing test instead of a mysteriously bad
fit.

Out of scope: Hessian checking, complex-step differentiation, and anything
fast enough for training. It costs two loss evaluations per parameter, which
is fine in a test and far too slow inside an optimiser.

## Structures

### Public interface

```python
def numerical_grad(f, x, eps=1e-6) -> np.ndarray
def rel_error(a, b) -> float
def check_grad(f, grad, x, eps=1e-6, tol=1e-7) -> GradCheckResult
def check_grads(loss, grads, params, eps=1e-6, tol=1e-7) -> dict[str, GradCheckResult]
```

- `f(x) -> float` is a scalar loss of an array of any shape.
- `grad(x) -> array` returns an array with the same shape as `x`.
- For `check_grads`, `params` is a dict of named arrays (such as
  `{"W1", "b1", "W2", "b2"}`), `loss(params) -> float`, and
  `grads(params) -> dict` with one gradient per key.

### Class and function reference

#### `GradCheckResult` (dataclass)

The outcome of one gradient check: the two gradients that were compared,
how far apart they are, and whether that counts as a pass. You get one back
from `check_grad`, or one per parameter from `check_grads`, and normally
just `assert` it. Fields are listed in the table below.

- `__bool__()`: returns `passed`, so `assert check_grad(...)` fails exactly
  when the check fails.
- `__repr__()`: one line with the status, `rel_error` and `worst_index`,
  which is what pytest prints when the assertion fails.

#### `numerical_grad(f, x, eps=1e-6)`

Estimates the gradient of a scalar function by central differences: for
each coordinate, nudge it up and down by `eps` and take the slope.

- **Arguments:** `f`, a function from an array to a float; `x`, the point,
  an array of any shape; `eps`, the step size.
- **Returns:** an array with the shape of `x`.
- **Raises:** nothing of its own. `x` is not modified.

#### `rel_error(a, b)`

Scale-free distance between two arrays, `‖a − b‖ / (‖a‖ + ‖b‖)`, so the
same tolerance works for small and large gradients.

- **Arguments:** `a`, `b`, arrays of the same shape.
- **Returns:** a float in [0, 1]; 0 when both arrays are zero.
- **Raises:** nothing.

#### `check_grad(f, grad, x, eps=1e-6, tol=1e-7)`

Tests an analytic gradient function against `numerical_grad` at one point.
This is the call module tests use.

- **Arguments:** `f`, the loss; `grad`, the gradient function under test;
  `x`, the point; `eps`, the finite-difference step; `tol`, the largest
  relative error that passes.
- **Returns:** a `GradCheckResult`.
- **Raises:** `ValueError` if `grad(x)` does not have the shape of `x`.

#### `check_grads(loss, grads, params, eps=1e-6, tol=1e-7)`

Runs `check_grad` once per named parameter array, holding the others fixed.
For models with several parameter arrays, such as the MLP.

- **Arguments:** `loss`, a function from a dict of arrays to a float;
  `grads`, a function from the same dict to a dict of gradients; `params`,
  the dict to check at; `eps` and `tol` as for `check_grad`.
- **Returns:** a dict from parameter name to `GradCheckResult`.
- **Raises:** `KeyError` if `grads` leaves out a parameter.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_TINY` | Constant 1e-300, the floor on `rel_error`'s denominator so 0/0 gives 0 |

### `GradCheckResult` (dataclass)

| Field | Type | Meaning |
|---|---|---|
| `rel_error` | `float` | `\|\|num - ana\|\| / (\|\|num\|\| + \|\|ana\|\|)` |
| `passed` | `bool` | `rel_error <= tol` |
| `numeric` | `ndarray` | Central-difference gradient, same shape as `x` |
| `analytic` | `ndarray` | The gradient under test, same shape as `x` |
| `worst_index` | `tuple` | Index of the entry with the largest absolute disagreement |

`__bool__` returns `passed`, so `assert check_grad(f, g, x)` works in tests.
`__repr__` prints the status, error and worst index, which is what pytest
shows when the assertion fails.

### Contracts

- Inputs are never modified: `numerical_grad` and `check_grads` work on
  private copies, and `grad` is called on a copy.
- `check_grad` raises `ValueError` if `grad(x)` has the wrong shape.
- `check_grads` raises `KeyError` if `grads()` leaves out a parameter.
- Reading `rel_error`: below 1e-7 passes, around 1e-4 usually means one term
  is wrong, and near 1 means the gradient is wrong altogether.

### Dependencies

NumPy only. No other `mlfs` module.

## Tests

`tests/test_gradcheck.py`: the numerical gradient of a quadratic is exact to
tolerance; a correct gradient passes; a deliberately wrong one fails and
`worst_index` points at the bad entry; matrix-shaped parameters work; the
logistic loss gradient passes; inputs are not modified; a shape mismatch
raises; `rel_error` is 0 when both arrays are 0; and `check_grads` checks each
named parameter.

## Code walkthrough

### `numerical_grad`: central differences

Nudge one coordinate up and down by `eps` and measure the slope:

```python
flat_x[i] = orig + eps;  f_plus  = float(f(x))
flat_x[i] = orig - eps;  f_minus = float(f(x))
flat_x[i] = orig
flat_g[i] = (f_plus - f_minus) / (2.0 * eps)
```

- **Why central, not forward** (`(f(x+eps) - f(x)) / eps`)? Expand both sides
  with Taylor's theorem and the f'' terms cancel. That makes the error
  O(eps²) instead of O(eps).
- **Why eps = 1e-6?** Two errors pull in opposite directions. Truncation
  error (eps²) wants a small eps. But each f value carries round-off of about
  1e-16 × |f|, and dividing by 2·eps makes round-off grow like 1e-16 / eps.
  The two balance at roughly eps ≈ 1e-5 to 1e-6.
- `np.array(x, dtype=float, order="C")` makes a private C-contiguous copy
  even for transposed inputs. Both this copy and `np.empty_like(x)` for
  the gradient can then be reshaped to flat views in C order. Writes to
  `flat_x` perturb the array passed to `f`, and writes to `flat_g` fill `grad`.
- Each coordinate is restored (`flat_x[i] = orig`) before moving on, so only
  one coordinate is ever perturbed.

### `rel_error`: a scale-free comparison

`||a − b|| / (||a|| + ||b||)`. An absolute gap of 1e-3 is nothing if the
gradient has size 1e4, and fatal if it has size 1e-3. Dividing by the sizes
makes the number scale-free. `max(den, _TINY)` (with `_TINY = 1e-300`) stops
0/0 when both gradients are zero and returns 0 instead.

### `check_grad`

1. Call `grad(x.copy())` so a gradient function that mutates its input cannot
   corrupt the check.
2. Check the shape, raising `ValueError` on a mismatch. Without this, NumPy
   broadcasting could make a wrong-shaped gradient look plausible.
3. Compute the numerical gradient and the relative error.
4. `np.unravel_index(np.argmax(np.abs(numeric - analytic)), x.shape)` turns
   the flat position of the largest disagreement back into an index of `x`.
   This usually points straight at the buggy term, such as a bias.
5. Return a `GradCheckResult`, converting NumPy scalars to plain `bool` and
   `int` so the result prints cleanly.

### `check_grads`: several named parameter arrays

It copies `params`, calls `grads` once to get every analytic gradient, and
checks no key is missing. Then for each name it builds a one-array loss that
swaps in a trial value for that name while holding the rest fixed, and runs
`check_grad` on it.

One Python detail: `def f_name(value, name=name)` uses a default argument to
freeze `name`. Without it, every closure would see the *last* name in the loop
(Python's late-binding gotcha). The `lambda _x, name=name:
analytic_all[name]` does the same for the analytic side, which ignores its
argument because the gradient was already computed.

### Changes from the design

None: this design doc was written after the code, to backfill the convention.
