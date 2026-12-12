# `mlfs/linear/base.py`

Status: Walkthrough done
Module: 1, linear regression
Derivation: none (plumbing shared by the Module 1 models)

## Purpose

The small pieces every Module 1 regressor needs and none of them owns:
input checking, the two ways of handling an intercept (centring the data,
or prepending a column of ones), the `predict` and `score` methods of a
model whose prediction is `X @ coef_ + intercept_`, and `solve_svd`, the
minimum-norm least-squares solve that both OLS and LWR use.

These used to live in `ols.py` (and the ones column in `lms.py`), which
made `lms.py` and `lwr.py` import from files whose algorithms they do not
use. With this file, each model depends on `base` plus only the algorithms
it really uses:

| File | Depends on |
|---|---|
| `ols.py` | `base`, `core.numerics` |
| `lms.py` | `base`, `core.optim` |
| `lwr.py` | `base` (including `solve_svd`), `core.kernels`, `core.metrics` |
| `ridge.py` | `base`, `core.numerics` |
| `lasso.py` | `base` |

No model file imports another model file.

Out of scope: model-specific algorithms. A solver lives here only when
more than one model file needs it (so far, only `solve_svd`).

## Structures

### Public interface

```python
def check_Xy(X, y) -> tuple[np.ndarray, np.ndarray]
def add_intercept(X, fit_intercept=True) -> np.ndarray
def center_data(X, y, fit_intercept=True)
    -> tuple[np.ndarray, np.ndarray, np.ndarray, float]   # Xc, yc, x_mean, y_mean
def solve_svd(X, y, rcond=None) -> tuple[np.ndarray, int, np.ndarray]  # coef, rank, s

class LinearModel:                        # base class, not used directly
    coef_: np.ndarray                     # (p,)
    intercept_: float
    def predict(self, X) -> np.ndarray: ...
    def score(self, X, y) -> float: ...
```

### Class and function reference

#### `check_Xy(X, y)`

The input check every Module 1 `fit` starts with. It returns float
**copies**, so nothing downstream can modify the caller's arrays.

- **Arguments:** `X`, array-like `(n, p)`; `y`, array-like `(n,)`.
- **Returns:** `(X, y)` as new float arrays.
- **Raises:** `ValueError` if `X` is not 2-D, `y` is not 1-D, or their
  lengths differ.

#### `add_intercept(X, fit_intercept=True)`

The notes' intercept convention: prepend a column of ones (`x₀ = 1`), so
that `θ₀` is the intercept and is fitted by the same rule as the slope.
Used by the models that do not centre: `lms.py` and `lwr.py`.

- **Arguments:** `X`, `(n, p)`; `fit_intercept`, if `False` the function
  only returns a float copy.
- **Returns:** `(n, p + 1)` with the ones first, or `(n, p)`.

#### `center_data(X, y, fit_intercept=True)`

The closed-form models' intercept convention: subtract the column means of
`X` and the mean of `y`, solve for the slope without an intercept, then
recover it as `ȳ − x̄ᵀβ`. This keeps the intercept out of the ridge and
lasso penalties, as in scikit-learn.

- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`; `fit_intercept`, if `False`
  the data are returned as float copies with zero means reported.
- **Returns:** `(Xc, yc, x_mean, y_mean)`: centred copies, the `(p,)`
  column means and the scalar mean of `y`.
- **Raises:** as `check_Xy`.

#### `solve_svd(X, y, rcond=None)`

Factorises `X = U S Vᵀ` (thin SVD) and returns `β = V S⁺ Uᵀy`, where `S⁺`
inverts the singular values above `rcond · s_max` and zeroes the rest. For a
full-rank X this is the least-squares solution; for a rank-deficient X,
including `p > n`, it is the **minimum-norm** least-squares solution.
Used by `ols.LinearRegression(solver="svd")` (and re-exported from
`ols.py` under the same name), by `lwr.py` for its weighted solves, and by
the double-descent experiment through `LinearRegression`.

- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`; `rcond`, the relative cutoff,
  default `max(n, p) · machine epsilon` (NumPy's `lstsq` default).
- **Returns:** `(β, rank, s)`: the `(p,)` solution, the number of singular
  values kept, and all singular values, largest first.

#### `LinearModel` (class)

The base for every Module 1 regressor whose prediction is
`X @ coef_ + intercept_`. Subclasses set `coef_` and `intercept_` in
`fit`. It is not meant to be instantiated on its own. LWR does not use it,
because it has no single `coef_`.

- `predict(X)`: returns `X @ coef_ + intercept_`, shape `(n,)`. Raises
  `RuntimeError` before `fit`, and `ValueError` if `X` does not have `p`
  columns.
- `score(X, y)`: R² of the predictions, via `mlfs.core.metrics.r2_score`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `LinearModel._check_fitted()` | Raises `RuntimeError` if `coef_` is not set |

### Contracts

- Every function returns new arrays; inputs are never modified.
- Nothing here imports another `mlfs.linear` file, so `base` can never be
  part of an import cycle.

### Dependencies

NumPy and `mlfs.core.metrics.r2_score`. Used by every Module 1 file.

## Tests

`tests/test_base.py`:

- `check_Xy` returns copies (changing the result leaves the input alone)
  and raises on a 1-D `X`, a 2-D `y` and mismatched lengths.
- `add_intercept` prepends exactly one column of ones, and without an
  intercept returns an equal copy.
- `center_data` gives zero column means and a zero-mean `y`, returns the
  means it removed, and with `fit_intercept=False` returns the data
  unchanged with zero means.
- `LinearModel.predict` raises `RuntimeError` before `coef_` is set and
  `ValueError` on a wrong column count; with `coef_` and `intercept_` set by
  hand it returns `X @ coef_ + intercept_`, and `score` returns 1.0 on
  data it predicts exactly.

`solve_svd` is tested in `tests/test_ols.py` (minimum norm on wide data,
agreement with `pinv`). `tests/test_linear_cross_val.py` checks that every
Module 1 model (OLS, LMS, ridge, lasso and LWR, each set up to reproduce
OLS) works with `core.splits.cross_val_score` and gives scikit-learn's
fold scores. The models' own tests cover the rest again through `fit` and
`predict`.

## Code walkthrough

All four pieces were moved without change in behaviour: `check_Xy` was
`ols._check_Xy`, `add_intercept` was `lms._design`, and `center_data` and
`LinearModel` were in `ols.py`.

- **`check_Xy`** uses `np.array(..., dtype=float)`, which always copies,
  and then checks dimensions and lengths.
- **`add_intercept`** is `np.column_stack([np.ones(n), X])`. With
  `fit_intercept=False` it returns `np.array(X, dtype=float)`, a copy, so
  callers can rely on getting a new array either way.
- **`center_data`** calls `check_Xy`, then subtracts `X.mean(axis=0)` and
  `y.mean()`. Without an intercept it returns zero means, so the caller's
  `intercept_ = y_mean − x_mean @ coef` formula gives 0 with no special
  case.
- **`LinearModel`** checks for `coef_` (set only by `fit`) before
  predicting, then checks the column count, so a model fitted on `p`
  features fails loudly on `p − 1` instead of broadcasting.

**`solve_svd`** was moved here from `ols.py` on 12 Dec 2026, unchanged, so
that `lwr.py` no longer imports a model file. Its walkthrough is in
[ols.md](ols.md), under `solve_svd`.

### Changes from the design

None: this doc was written before the move, and the move is mechanical.
`solve_svd` was added later, for the reason above.
`check_Xy` and `add_intercept` lost their leading underscores because they
are now imported across files.
