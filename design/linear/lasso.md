# `mlfs/linear/lasso.py`

Status: Walkthrough done
Module: 1, linear regression
Derivation: `notes/linear.md` (the L1 regulariser is notes 9.1; coordinate
descent itself is notes 6.8.1, met again in SMO)

## Purpose

The lasso: least squares plus an L1 penalty on the slope. Unlike ridge it
sets coefficients **exactly** to zero once the penalty is large enough, so it
selects features. The L1 norm has no gradient at zero, so neither the closed
forms in `ols.py` and `ridge.py` nor the gradient methods in `optim` apply.
It is fitted instead by cyclic coordinate descent: minimise over one
coefficient at a time, which for this objective has a closed-form answer,
the soft-thresholding operator.

The file also computes the lasso path: the solution over a decreasing grid
of penalties, each fit warm-started from the previous one. The plan's
verification for Module 1 lives here: coefficients hit exactly zero as the
penalty grows.

Callers: `tests/test_lasso.py`, and optionally the Module 1 experiment (a
lasso path plot is a natural second panel).

Out of scope: elastic net, random or greedy coordinate order, screening
rules, and LARS.

## Structures

### Notation

| Code | Notes (9.1) | Meaning |
|---|---|---|
| `coef_` (β in this doc) | `θ` (slope) | Sparse slope |
| `alpha` | `λ` in `J(θ) + λ‖θ‖₁` | With `J` the averaged loss `(1/2n)‖y − Xθ‖²`, `alpha = λ` exactly. Not the notes' `α`, which is a learning rate |
| `soft_threshold` | (not in the notes) | Closed-form one-coordinate minimiser |
| `p` | `d` | Number of features |

### Public interface

```python
def soft_threshold(z, t) -> np.ndarray | float
def alpha_max(X, y, fit_intercept=True) -> float

class Lasso(LinearModel):
    def __init__(self, alpha=1.0, fit_intercept=True, max_iter=1000,
                 tol=1e-4): ...
    def fit(self, X, y, coef_init=None) -> "Lasso": ...

def lasso_path(X, y, alphas=None, n_alphas=100, eps=1e-3,
               fit_intercept=True, max_iter=1000, tol=1e-4)
    -> tuple[np.ndarray, np.ndarray, np.ndarray]    # alphas, coefs (n_alphas, p), intercepts
```

### Class and function reference

#### `soft_threshold(z, t)`

The soft-thresholding operator `S(z, t) = sign(z) · max(|z| − t, 0)`: the
minimiser of `½(b − z)² + t|b|` over `b`. Values within `t` of zero
become exactly `0.0`, which is where the lasso's sparsity comes from.

- **Arguments:** `z`, a float or array; `t`, a float `≥ 0`.
- **Returns:** same shape as `z`.
- **Raises:** `ValueError` if `t < 0`.

#### `alpha_max(X, y, fit_intercept=True)`

The smallest penalty for which the lasso solution is all zeros:
`max_j |X_jᵀ y| / n` on centred data. At `β = 0` this is the largest
gradient entry of the squared loss, so any larger `alpha` holds every
coefficient at zero (the subgradient condition). The path starts here.

- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`; `fit_intercept`, whether to
  centre first.
- **Returns:** a float `≥ 0`.

#### `Lasso` (class)

The lasso with scikit-learn's objective, so `alpha` means the same thing as
in `sklearn.linear_model.Lasso`:

  `(1 / 2n) ‖y − Xβ − b‖² + α ‖β‖₁`, intercept `b` unpenalised.

Note the `1/(2n)`: an average, unlike `ridge.py`'s sum. Both follow
scikit-learn so the tests can compare directly.

- `__init__(alpha=1.0, fit_intercept=True, max_iter=1000, tol=1e-4)`:
  `alpha ≥ 0` is the penalty; `max_iter` caps the number of full sweeps
  over the coordinates; the run stops when the largest coefficient change
  in a sweep is at most `tol` (absolute). **This is not scikit-learn's
  test**, which stops on the duality gap, so the same `tol` means different
  things in the two. On strongly correlated features both can stop far from
  the optimum at their defaults (`tol=1e-4`, `max_iter=1000`): in a check
  with 10 nearly collinear columns and `alpha=0.001`, both hit `max_iter`
  with coefficients 0.87 away from the tight-`tol` answer. The tests
  therefore use `tol=1e-10`. Raises `ValueError` for a
  negative `alpha`.
- `fit(X, y, coef_init=None)`: centres the data, runs coordinate descent
  from `coef_init` (zeros by default; `lasso_path` passes the previous
  solution here, the warm start), sets the fitted attributes below and
  returns `self`. If `max_iter` sweeps pass without meeting `tol`, it
  sets `converged_ = False` and issues a `RuntimeWarning` rather than
  raising. Raises `ValueError` if `coef_init` has the wrong length.
- `predict(X)`, `score(X, y)`: inherited from `base.LinearModel`.

#### `lasso_path(X, y, alphas=None, n_alphas=100, eps=1e-3, fit_intercept=True, max_iter=1000, tol=1e-4)`

Fits the lasso for a decreasing sequence of penalties, warm-starting each
fit from the previous solution, which is much faster than fitting each
`alpha` from zero.

- **Arguments:** `X`, `y` as above; `alphas`, an explicit grid (sorted
  into decreasing order), or `None` for `n_alphas` log-spaced values from
  `alpha_max(X, y)` down to `eps · alpha_max`; the rest as for `Lasso`.
- **Returns:** `(alphas, coefs, intercepts)`: the `(k,)` grid in decreasing
  order, the `(k, p)` coefficients (row `i` for `alphas[i]`), and the
  `(k,)` intercepts.
- **Raises:** `ValueError` for a negative penalty or `eps` outside (0, 1].

#### Internal helpers

| Helper | What it does |
|---|---|
| `_coordinate_descent(X, y, alpha, beta, max_iter, tol)` | The core loop on centred data; returns `(beta, n_iter, objective_history, converged)` |
| `_objective(X, y, beta, alpha)` | `(1/2n)‖y − Xβ‖² + α‖β‖₁` on centred data, for the history |

The core loop, for reference (the derivation belongs in `notes/`):
keep the residual `r = y − Xβ`; for each `j`, form
`ρ_j = X_jᵀ r / n + z_j β_j` with `z_j = ‖X_j‖² / n`, set
`β_j ← S(ρ_j, α) / z_j`, and update `r` by the change in `β_j`. Each
coordinate update costs O(n), a sweep O(np). Columns with `z_j = 0`
(constant after centring) stay at zero.

### Classes and data structures

Fitted attributes of `Lasso`:

| Field | Type | Meaning |
|---|---|---|
| `coef_` | `(p,)` float | Sparse slope; entries are exactly `0.0` where soft-thresholding zeroed them |
| `intercept_` | float | `ȳ − x̄ᵀβ`, or `0.0` without an intercept |
| `n_iter_` | int | Full sweeps run |
| `loss_history_` | `(n_iter_ + 1,)` float | The lasso objective at the start and after each sweep |
| `converged_` | bool | Whether the `tol` test was met within `max_iter` |

### Contracts

- Exact zeros: a coefficient that soft-thresholding zeroes is stored as
  `0.0`, not as a small float, so `np.count_nonzero(coef_)` counts the
  selected features.
- The intercept is never penalised.
- Inputs and `coef_init` are never modified.
- Not converging is a warning, not an error, matching scikit-learn's
  `ConvergenceWarning` behaviour.

### Dependencies

NumPy; `mlfs.linear.base` (`LinearModel`, `center_data`). No use of
`optim`: the objective is not differentiable, which is the reason this file
has its own solver.

## Tests

`tests/test_lasso.py`, on the shared well-conditioned data plus a sparse
problem (`n=100, p=20`, only 5 nonzero true coefficients).

1. **Gradient check, in subgradient form.** The smooth part's gradient
   `−Xᵀ(y − Xβ)/n` passes `check_grad`. At the fitted solution (with
   `tol=1e-10`), the optimality (KKT) conditions hold to `1e-6`: for every
   `j` with `β_j ≠ 0`, `X_jᵀ r / n = α · sign(β_j)`; for every `j` with
   `β_j = 0`, `|X_jᵀ r / n| ≤ α`. This is the lasso's replacement for a
   zero gradient.
2. **Agreement with scikit-learn.** For `alpha` at 0.5, 0.1 and 0.01 of
   `alpha_max`, with and without an intercept, `coef_` and `intercept_`
   match `sklearn.linear_model.Lasso(tol=1e-12, max_iter=100000)` to
   `atol=1e-6` (our `tol=1e-10`). The same holds row by row for
   `lasso_path` on a 20-point grid.
3. **Invariants.**
   - Exact zeros: for `alpha ≥ alpha_max`, `coef_` is exactly all zeros
     (`np.all(coef_ == 0.0)`); just below `alpha_max`, exactly one
     coefficient is nonzero. Along the path on the sparse problem, the count
     of nonzeros at the largest penalties is 0 and at the smallest is `p`.
   - Orthogonal design: when `XᵀX / n = I`, the lasso solution equals
     `soft_threshold(β_OLS, α)` to `1e-10`.
   - Descent: `loss_history_` is non-increasing (to `1e-12`), since each
     coordinate step exactly minimises the objective in that coordinate.
   - Limit: at a tiny `alpha` (`1e-8`) the solution matches OLS to `1e-5`.
4. **`soft_threshold` and errors.** `soft_threshold` returns exact zeros
   inside `[−t, t]` and shifts values outside by `t` toward zero; negative
   `t` or `alpha` raise `ValueError`; `max_iter=1` on a hard problem sets
   `converged_ = False` and warns; inputs are not modified.

## Code walkthrough

### `soft_threshold`

`np.sign(z) * np.maximum(np.abs(z) - t, 0.0)`. Inside `[−t, t]` the
`maximum` gives exactly `0.0`, and `sign(z)·0.0` is still `0.0`, so zeros
are exact, not small floats. A scalar input returns a Python float.

### `alpha_max`

Centres the data and returns `max_j |X_jᵀ y| / n`. At `β = 0` the
coordinate update computes `ρ_j = X_jᵀ y / n`, and soft-thresholding at
`α ≥ |ρ_j|` keeps every coordinate at zero, so no coordinate ever moves.

### `_coordinate_descent`, the core loop

```python
z = sum(X**2, axis=0) / n            # z_j = ||X_j||² / n
r = y - X @ beta                     # residual, kept current
for each sweep:
    for j in range(p):
        rho = X[:, j] @ r / n + z[j] * beta[j]
        new = soft_threshold(rho, alpha) / z[j]
        r -= X[:, j] * (new - beta[j]); beta[j] = new
```

Fixing every coefficient but `β_j`, the objective is a one-dimensional
`½ z_j (β_j − ρ_j / z_j)² + α|β_j|` plus a constant, whose minimiser is
`S(ρ_j, α) / z_j`. `ρ_j` is the correlation of column `j` with the residual
**as if `β_j` were zero**, which is why `z_j β_j` is added back. Keeping `r`
up to date makes each coordinate step O(n) rather than O(np). Because each
step exactly minimises over its coordinate, the objective can only go down,
which is the `loss_history_` invariant. A sweep ends the run once the
largest change in it is at most `tol`. Columns that are constant after
centring have `z_j = 0` and are skipped.

The loop over coordinates is inherently sequential: each update uses the
residual left by the previous one. That is the one Python loop over
features in Module 1, allowed by the plan's exception.

### `Lasso.fit`

Centres, copies `coef_init` (so the caller's array is untouched), runs the
loop, warns with `RuntimeWarning` if `max_iter` sweeps did not converge, and
recovers the intercept as for OLS and ridge.

### `lasso_path`

Builds `n_alphas` values from `alpha_max` down to `eps · alpha_max` on a
log scale (`np.geomspace`), sorts any given grid in decreasing order, then
fits each penalty starting from the previous solution. Successive solutions
are close, so each warm-started fit needs only a few sweeps.

### Changes from the design

None to the interface. `alpha_max` returns 0 for data with no columns, and
`lasso_path` returns a grid of zeros if `alpha_max` is 0 (a constant `y`),
instead of failing in `geomspace`.
