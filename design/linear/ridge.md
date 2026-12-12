# `mlfs/linear/ridge.py`

Status: Walkthrough done
Module: 1, linear regression
Derivation: `notes/linear.md` (ridge is not in notes chapter 1; the L2
regulariser is notes 9.1, its Bayesian reading as a Gaussian prior is 9.4,
and its effect on double descent is 8.2)

## Purpose

Ridge regression in closed form: least squares plus an L2 penalty on the
slope, which shrinks the coefficients, makes the problem well posed even
when `p > n`, and trades a little bias for less variance.

Two solvers: a Cholesky solve of the penalised normal equations (the
default, fast) and an SVD, which shows the shrinkage directly (each singular
direction is scaled by `s² / (s² + α)`) and is what the double-descent
figure uses to sweep `α` cheaply on one factorisation.

Callers: `tests/test_ridge.py` and the Module 1 experiment (test error with
and without a ridge penalty as `p` passes `n`). Module 4's kernel ridge
regression is the dual of this file and can be checked against it with a
linear kernel.

Out of scope: choosing `α` (do it with `mlfs.core.splits.cross_val_score`),
per-feature penalties, and iterative solvers.

## Structures

### Notation

| Code | Notes (9.1, 9.4) | Meaning |
|---|---|---|
| `coef_` (β in this doc) | `θ` (slope) | Penalised slope |
| `alpha` | `λ` in `J(θ) + λ·R(θ)`, `R(θ) = ½‖θ‖²` | With `J` the averaged loss `½·mean(residual²)`, `alpha = n·λ`, because scikit-learn's ridge uses a sum of squares. Not the notes' `α`, which is a learning rate |
| `p` | `d` | Number of features |

### Public interface

```python
def ridge_solve(X, y, alpha, solver="cholesky") -> np.ndarray   # centred data

class Ridge(LinearModel):
    def __init__(self, alpha=1.0, solver="cholesky", fit_intercept=True): ...
    def fit(self, X, y) -> "Ridge": ...
```

### Class and function reference

#### `ridge_solve(X, y, alpha, solver="cholesky")`

Returns the minimiser of `‖y − Xβ‖² + α‖β‖²` for data that are already
centred (no intercept).

- `solver="cholesky"`: solves `(XᵀX + αI) β = Xᵀy` with
  `numerics.cholesky_solve`. When `p > n` it solves the equivalent
  `n × n` system instead, `β = Xᵀ (XXᵀ + αI)⁻¹ y`, so the cost is set by
  the smaller dimension. (That identity is the bridge to kernel ridge in
  Module 4.)
- `solver="svd"`: with `X = U S Vᵀ`, returns
  `β = V diag(s / (s² + α)) Uᵀy`.
- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`; `alpha`, a float `≥ 0`;
  `solver`, as above.
- **Returns:** `β`, `(p,)`.
- **Raises:** `ValueError` if `alpha < 0` or the solver is unknown;
  `np.linalg.LinAlgError` from the Cholesky solver if `alpha = 0` and X is
  rank-deficient. With `alpha = 0` the SVD solver returns the
  minimum-norm least-squares solution (it inverts only nonzero singular
  values, as `base.solve_svd` does).

#### `Ridge` (class)

Ridge regression with an unpenalised intercept. The objective is
scikit-learn's: `‖y − Xβ − b‖² + α‖β‖²`, a **sum** of squares, not an
average, so `alpha` means the same thing here as in
`sklearn.linear_model.Ridge` and the tests can compare directly.

- `__init__(alpha=1.0, solver="cholesky", fit_intercept=True)`: the
  penalty strength and the solver for `ridge_solve`.
- `fit(X, y)`: centres the data with `base.center_data` (so the intercept is
  not penalised), calls `ridge_solve`, sets `coef_` and `intercept_`, and
  returns `self`. Raises what `ridge_solve` raises.
- `predict(X)`, `score(X, y)`: inherited from `base.LinearModel`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_ridge_cholesky(X, y, alpha)` | The primal (`p ≤ n`) or dual (`p > n`) Cholesky solve |
| `_ridge_svd(X, y, alpha)` | The SVD formula, with singular values below the `rcond` cutoff treated as zero |

### Classes and data structures

Fitted attributes of `Ridge`:

| Field | Type | Meaning |
|---|---|---|
| `coef_` | `(p,)` float | Penalised slope β |
| `intercept_` | float | `ȳ − x̄ᵀβ`, or `0.0` without an intercept |

### Contracts

- The penalty is a sum-of-squares convention (scikit-learn's), unlike the
  averaged losses of `optim` and `lms.py`. The difference is a factor of
  `n` in `alpha`, and this doc and the class docstring both say so.
- The intercept is never penalised.
- Inputs are never modified; no explicit inverse is formed.

### Dependencies

NumPy; `mlfs.core.numerics.cholesky_solve`; `mlfs.linear.base`
(`LinearModel`, `center_data`). Used by the Module 1 experiment and as the
reference for Module 4's kernel ridge regression.

## Tests

`tests/test_ridge.py`, on the shared synthetic data from
`tests/test_ols.py`.

1. **Gradient check.** The gradient of the ridge objective,
   `2Xᵀ(Xβ − y) + 2αβ`, passes `check_grad` at a random β; at the fitted
   `coef_` (centred data) its norm is below 1e-8.
2. **Agreement with scikit-learn.** For `alpha` in `{0.01, 1, 100}`, both
   solvers, with and without an intercept, `coef_` and `intercept_` match
   `sklearn.linear_model.Ridge` to `atol=1e-6`. Also on the wide data
   (`p > n`), where the Cholesky solver takes the dual branch.
3. **Invariants.**
   - Shrinkage: `‖coef_‖` is non-increasing as `alpha` grows over a
     log-spaced grid, and tends to 0 for very large `alpha`.
   - Limit: as `alpha → 0` the SVD solution approaches the OLS solution
     on full-rank data and the minimum-norm solution on the wide data
     (to `1e-6` at `alpha = 1e-10`).
   - Primal and dual agree: on data with `p` close to `n`, solving the
     `p × p` and the `n × n` system gives the same β to `1e-10`.
   - Adding a constant to `y` changes only `intercept_`.
4. **Errors.** Negative `alpha` and an unknown solver raise `ValueError`;
   `alpha=0` with the Cholesky solver on the wide data raises
   `LinAlgError`; inputs are not modified.

## Code walkthrough

### `ridge_solve` and its two solvers

`ridge_solve` checks `alpha ≥ 0` and the solver name, copies the inputs
with `core.validation.check_Xy`, and dispatches.

**`_ridge_cholesky`** chooses the smaller system:

```python
if p <= n:
    return cholesky_solve(X.T @ X + alpha * I_p, X.T @ y)      # primal, p × p
return X.T @ cholesky_solve(X @ X.T + alpha * I_n, y)          # dual, n × n
```

The two are equal because `(XᵀX + αI)⁻¹Xᵀ = Xᵀ(XXᵀ + αI)⁻¹` (multiply both
sides by `(XᵀX + αI)` on the left and by `(XXᵀ + αI)` on the right). With
`α > 0` both matrices are positive definite even when X is rank-deficient,
so the Cholesky factorisation exists. With `α = 0` and a rank-deficient X it
fails and `LinAlgError` propagates, as the design says. The dual form is
`α (XXᵀ + αI)⁻¹ y` read as "one weight per training point", which is
exactly kernel ridge regression with a linear kernel (Module 4).

**`_ridge_svd`**:

```python
keep = s > max(n, p) * eps * s[0]
return Vt.T @ ((s / (s**2 + alpha)) * (U.T @ y))
```

Each component of `y` along a left singular vector is multiplied by
`s / (s² + α)` instead of OLS's `1/s`. For large `s` the two agree; for
small `s` ridge's factor goes to zero instead of blowing up, and it is
never more than `1 / (2√α)`. Singular values below the cutoff are dropped,
so at `α = 0` the formula becomes `1/s` on the kept directions: the
minimum-norm solution, matching `base.solve_svd`. The cutoff is written
here rather than calling `base.solve_svd`, because ridge needs the
factors themselves; `ridge.py` depends only on `base` and `core.numerics`.

### `Ridge`

`fit` centres with `base.center_data` (so the intercept is never
penalised), calls `ridge_solve`, and recovers `intercept_ = ȳ − x̄ᵀβ`.
Shifting `y` by a constant only shifts `ȳ`, so it changes `intercept_`
and nothing else; a test checks this.

### Changes from the design

- `Ridge.__init__` validates `alpha` and `solver` itself, so a bad value
  fails at construction rather than at `fit`.
- The SVD cutoff is a local line, the same rule as `base.solve_svd`, because
  the ridge formula needs `s` and `U` themselves rather than a solution.
