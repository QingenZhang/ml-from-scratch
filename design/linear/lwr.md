# `mlfs/linear/lwr.py`

Status: Design (optional in `BUILD_PLAN.md`: cut first if Module 1 overruns)
Module: 1, linear regression
Derivation: `notes/linear.md` (notes 1.4, locally weighted linear regression)

## Purpose

Locally weighted linear regression (LWR): to predict at a query point `x`,
fit a fresh weighted least-squares line in which training example `i` has
weight

  `w⁽ⁱ⁾ = exp(−‖x⁽ⁱ⁾ − x‖² / (2τ²))`,

then evaluate that line at `x`. The bandwidth `τ` sets how local the fit
is. It is the notes' first **non-parametric** method: there is no fixed
parameter vector to learn, so `fit` only stores the training data, and all
the work happens in `predict`.

Callers: `tests/test_lwr.py`; optionally a small figure of fits at several
`τ` on 1-D data.

Out of scope: a per-feature metric (`Σ` in the notes' generalised
weighting), choosing `τ` (use `cross_val_score`), and fast neighbour search.

## Structures

### Public interface

```python
def lwr_weights(X_train, X_query, tau) -> np.ndarray            # (m, n)

class LocallyWeightedRegression:
    def __init__(self, tau=1.0, fit_intercept=True, rcond=None): ...
    def fit(self, X, y) -> "LocallyWeightedRegression": ...
    def local_fit(self, x) -> tuple[np.ndarray, float]           # coef, intercept at one query
    def predict(self, X) -> np.ndarray: ...
    def score(self, X, y) -> float: ...
```

### Class and function reference

#### `lwr_weights(X_train, X_query, tau)`

The Gaussian weights of notes 1.4 for every pair of query and training
point, computed at once from `mlfs.core.kernels.squared_distances`. For
numerical safety each row is computed as
`exp(−(d²ᵢ − min_k d²ₖ) / (2τ²))`, so the nearest training point always
has weight 1. A weighted least-squares solution is unchanged when all its
weights are multiplied by the same constant, so this changes no answer,
but it stops every weight underflowing to zero when the query is far from
the data or `τ` is small (the same trick as log-sum-exp).

- **Arguments:** `X_train`, `(n, p)`; `X_query`, `(m, p)`; `tau`, a float
  `> 0`.
- **Returns:** `(m, n)` weights in `(0, 1]`, with at least one 1 per row.
- **Raises:** `ValueError` if `tau ≤ 0` or the column counts differ.

#### `LocallyWeightedRegression` (class)

The LWR model. It does not inherit `LinearModel`, because it has no single
`coef_`: each query gets its own line.

- `__init__(tau=1.0, fit_intercept=True, rcond=None)`: `tau` is the
  bandwidth; with `fit_intercept` each local line has its own intercept (a
  column of ones is prepended, as in the notes); `rcond` is passed to the
  SVD solve. Raises `ValueError` if `tau ≤ 0`.
- `fit(X, y)`: checks shapes and stores copies of the training data as
  `X_` and `y_`. Returns `self`. No computation: this is what
  "non-parametric" means here.
- `local_fit(x)`: the weighted least-squares line for one query point `x`
  of shape `(p,)`. Solves `min_θ Σᵢ w⁽ⁱ⁾ (θᵀx⁽ⁱ⁾ − y⁽ⁱ⁾)²` by scaling each row of
  the design and of `y` by `√w⁽ⁱ⁾` and calling `ols.solve_svd`. The SVD
  route returns the minimum-norm solution when the effective weights leave
  the local problem rank-deficient (small `τ`), instead of failing.
  Returns `(coef, intercept)`.
- `predict(X)`: for each row of `X`, the value of its local line at that
  row, shape `(m,)`. The weights for all queries come from one
  `lwr_weights` call; the solves loop over query points, one `(n, p+1)`
  SVD each. That loop is inherent to the method (a different weighted
  problem per query), which is the exception `BUILD_PLAN.md` allows to its
  "no loops over samples" rule. Raises `RuntimeError` before `fit`.
- `score(X, y)`: R² via `mlfs.core.metrics.r2_score`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_solve_weighted(A, y, w, rcond)` | Weighted least squares via `ols.solve_svd(√w · A, √w · y)`; shared by `local_fit` and `predict` |

### Classes and data structures

Attributes of a fitted `LocallyWeightedRegression`:

| Field | Type | Meaning |
|---|---|---|
| `X_` | `(n, p)` float | Copy of the training inputs |
| `y_` | `(n,)` float | Copy of the training targets |

### Contracts

- Prediction costs O(m · n · p²): every query touches every training
  point. That is the price of the method, and the notes' reason for
  calling it non-parametric.
- `fit` copies its inputs, so later changes to the caller's arrays do not
  change the model.
- No explicit inverse is formed.

### Dependencies

NumPy; `mlfs.core.kernels.squared_distances`; `mlfs.core.metrics.r2_score`;
`mlfs.linear.ols.solve_svd`. Nothing depends on it.

## Tests

`tests/test_lwr.py`, on 1-D and 3-D synthetic data. scikit-learn has no LWR,
so the reference is a weighted `LinearRegression` at each query point.

1. **Gradient check.** For one query point, the weighted loss
   `½ Σ w⁽ⁱ⁾ (θᵀx⁽ⁱ⁾ − y⁽ⁱ⁾)²` and its gradient `Xᵀ W (Xθ − y)` pass
   `check_grad`, and the gradient at `local_fit`'s solution has norm below
   `1e-8`.
2. **Agreement with scikit-learn.** At 10 query points, `predict` matches
   `sklearn.linear_model.LinearRegression().fit(X, y,
   sample_weight=w).predict(x)` to `atol=1e-6`, for `τ` in
   `{0.3, 1, 3}`, with `w` from the notes' formula directly.
3. **Invariants.**
   - Large bandwidth: with `τ = 1e6`, every weight is 1 to working
     precision and predictions equal global OLS to `1e-6`.
   - Linear reproduction: on noiseless data from a linear function, LWR
     predicts that function exactly (to `1e-8`) for every `τ`.
   - Small bandwidth: on 1-D data with distinct `x`, at `τ = 1e-3` the
     prediction at each training point equals its `y` to `1e-6`.
   - Weight scaling: a query far outside the data with a small `τ` still
     gives a finite prediction (the min-distance shift works), and
     `lwr_weights` rows each have a maximum of exactly 1.
   - Non-linear data: on `y = sin(x) + noise`, LWR with `τ = 0.5` has lower
     test MSE than OLS.
4. **Errors.** `tau ≤ 0` raises `ValueError`; `predict` before `fit`
   raises `RuntimeError`; a query with the wrong number of columns raises
   `ValueError`; inputs are not modified.

## Code walkthrough

*Added after implementation.*
