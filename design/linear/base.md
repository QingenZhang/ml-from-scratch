# `mlfs/linear/base.py`

Status: Walkthrough done
Module: 1, linear regression
Derivation: none (plumbing shared by the Module 1 models)

## Purpose

The small pieces every Module 1 regressor needs and none of them owns:
centring the data for the closed-form models' intercept, the `predict` and
`score` methods of a model whose prediction is `X @ coef_ + intercept_`,
and `solve_svd`, the minimum-norm least-squares solve that both OLS and
LWR use.

Input checking (`check_Xy`) and the other intercept convention, the ones
column (`add_intercept`), started here but moved to
[`mlfs/core/validation.py`](../core/validation.md) on 12 Dec 2026, because
Module 2 and every later module need them too and must not import
`linear`.

These used to live in `ols.py` (and the ones column in `lms.py`), which
made `lms.py` and `lwr.py` import from files whose algorithms they do not
use. With this file, each model depends on `base` plus only the algorithms
it really uses:

| File | Depends on |
|---|---|
| `ols.py` | `base`, `core.numerics`, `core.validation` |
| `lms.py` | `base`, `core.optim`, `core.validation` |
| `lwr.py` | `base` (`solve_svd` only), `core.kernels`, `core.metrics`, `core.validation` |
| `ridge.py` | `base`, `core.numerics`, `core.validation` |
| `lasso.py` | `base` |

No model file imports another model file.

Out of scope: model-specific algorithms. A solver lives here only when
more than one model file needs it (so far, only `solve_svd`).

## Structures

### Public interface

```python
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

#### `center_data(X, y, fit_intercept=True)`

The closed-form models' intercept convention: subtract the column means of
`X` and the mean of `y`, solve for the slope without an intercept, then
recover it as `ȳ − x̄ᵀβ`. This keeps the intercept out of the ridge and
lasso penalties, as in scikit-learn.

- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`; `fit_intercept`, if `False`
  the data are returned as float copies with zero means reported.
- **Returns:** `(Xc, yc, x_mean, y_mean)`: centred copies, the `(p,)`
  column means and the scalar mean of `y`.
- **Raises:** as `core.validation.check_Xy` (which it calls first).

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
  `RuntimeError` before `fit`, and `ValueError` (from
  `core.validation.check_X`) if `X` is not 2-D, is empty, has a NaN or
  inf, or does not have `p` columns.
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

NumPy, `mlfs.core.metrics.r2_score` and `mlfs.core.validation`
(`check_X`, `check_Xy`). Used by every Module 1 file.

## Tests

`tests/test_linear_base.py` (renamed from `test_base.py`, which would
collide with `glm/base.py`'s tests; see the naming rule in
[design/README.md](../README.md)). The `check_Xy` and `add_intercept`
tests moved with the functions to `tests/test_validation.py`.

- `center_data` gives zero column means and a zero-mean `y`, returns the
  means it removed, and with `fit_intercept=False` returns the data
  unchanged with zero means.
- `LinearModel.predict` raises `RuntimeError` before `coef_` is set and
  `ValueError` on a wrong column count; with `coef_` and `intercept_` set by
  hand it returns `X @ coef_ + intercept_`, and `score` returns 1.0 on
  data it predicts exactly.
- Every Module 1 model (OLS, LMS, ridge, lasso, LWR) raises `ValueError`
  from the shared check on NaN or empty input, in `fit` and in `predict`,
  instead of failing inside its solver.

`solve_svd` is tested in `tests/test_ols.py` (minimum norm on wide data,
agreement with `pinv`). `tests/test_linear_cross_val.py` checks that every
Module 1 model (OLS, LMS, ridge, lasso and LWR, each set up to reproduce
OLS) works with `core.splits.cross_val_score` and gives scikit-learn's
fold scores. The models' own tests cover the rest again through `fit` and
`predict`.

## Code walkthrough

`center_data` and `LinearModel` were moved here from `ols.py` without
change in behaviour.

- **`center_data`** calls `core.validation.check_Xy`, then subtracts `X.mean(axis=0)` and
  `y.mean()`. Without an intercept it returns zero means, so the caller's
  `intercept_ = y_mean − x_mean @ coef` formula gives 0 with no special
  case.
- **`LinearModel`** checks for `coef_` (set only by `fit`) before
  predicting, then calls `check_X(X, n_features=p)`, so a model fitted on
  `p` features fails loudly on `p − 1` (or on a NaN) instead of
  broadcasting.

**`solve_svd`** was moved here from `ols.py` on 12 Dec 2026, unchanged, so
that `lwr.py` no longer imports a model file. Its walkthrough is in
[ols.md](ols.md), under `solve_svd`.

### Changes from the design

None: this doc was written before the move, and the move is mechanical.
`solve_svd` was added later, for the reason above.
`check_Xy` and `add_intercept` lost their leading underscores because they
are imported across files, and on 12 Dec 2026 moved on to
`mlfs/core/validation.py`, gaining non-empty and finite checks, so that
Module 2 does not import `linear`. `LinearModel.predict` now uses
`core.validation.check_X` for its shape check.
