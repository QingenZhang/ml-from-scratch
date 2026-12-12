# `mlfs/linear/ols.py`

Status: Design
Module: 1, linear regression
Derivation: `notes/linear.md` (notes 1.2, the normal equations)

## Purpose

Ordinary least squares in closed form, three ways: the normal equations, a QR
factorisation and an SVD. The point is not just the answer but the comparison:
the three solvers agree on well-conditioned data and come apart on
ill-conditioned data, because the normal equations square the condition number
(κ(XᵀX) = κ(X)²) while QR and SVD work on X directly.

This file also holds the small base class that every Module 1 model shares
(intercept handling and `predict`), so `lms.py`, `ridge.py`, `lasso.py` and
`lwr.py` import it from here.

Callers: `tests/test_ols.py`, the other Module 1 files, and the Module 1
experiment, whose double-descent figure needs the minimum-norm least-squares
solution when there are more features than samples. Only the SVD solver
gives that.

Out of scope: gradient-based fitting (that is `lms.py`), sample weights
(`lwr.py` does its own weighted solves), multi-output targets (`y` is a
vector), and sparse inputs.

## Structures

### Public interface

```python
class LinearModel:                        # base class, not used directly
    coef_: np.ndarray                     # (p,)
    intercept_: float
    def predict(self, X) -> np.ndarray: ...
    def score(self, X, y) -> float: ...

def center_data(X, y, fit_intercept=True)
    -> tuple[np.ndarray, np.ndarray, np.ndarray, float]   # Xc, yc, x_mean, y_mean

def solve_normal(X, y) -> np.ndarray
def solve_qr(X, y) -> np.ndarray
def solve_svd(X, y, rcond=None) -> tuple[np.ndarray, int, np.ndarray]  # coef, rank, s

class LinearRegression(LinearModel):
    def __init__(self, solver="svd", fit_intercept=True, rcond=None): ...
    def fit(self, X, y) -> "LinearRegression": ...
```

### Class and function reference

#### `LinearModel` (class)

The shared base for every Module 1 regressor: a model whose prediction is
`X @ coef_ + intercept_`. Subclasses only have to set `coef_` and
`intercept_` in `fit`. It is not meant to be instantiated on its own.

- `predict(X)`: returns `X @ coef_ + intercept_`, shape `(n,)`. Raises
  `RuntimeError` if called before `fit`, and `ValueError` if `X` does not
  have `p` columns.
- `score(X, y)`: R² of the predictions, via `mlfs.core.metrics.r2_score`,
  so `cross_val_score` and the experiment can use any Module 1 model the
  same way.

#### `center_data(X, y, fit_intercept=True)`

Removes the column means of `X` and the mean of `y`, so the slope can be
solved without an intercept column and the intercept recovered afterwards
as `ȳ − x̄ᵀβ`. This is how scikit-learn handles the intercept for OLS, ridge
and lasso, and it keeps the intercept out of the ridge and lasso penalties.

- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`; `fit_intercept`, if `False`
  the data are returned as float copies with zero means reported.
- **Returns:** `(Xc, yc, x_mean, y_mean)`: centred copies, the `(p,)`
  column means and the scalar mean of `y`.
- **Raises:** `ValueError` if `X` is not 2-D, `y` is not 1-D, or their
  lengths differ.

#### `solve_normal(X, y)`

Solves the normal equations `XᵀX β = Xᵀy` with a Cholesky factorisation
(`mlfs.core.numerics.cholesky_solve`). Fastest of the three, and the least
accurate when X is ill-conditioned.

- **Arguments:** `X`, `(n, p)`; `y`, `(n,)`. No intercept handling: pass
  centred data.
- **Returns:** `β`, `(p,)`.
- **Raises:** `np.linalg.LinAlgError` if `XᵀX` is not positive definite
  (rank-deficient X, including any case with `p > n`).

#### `solve_qr(X, y)`

Factorises `X = QR` (thin QR, `np.linalg.qr`), then solves the triangular
system `R β = Qᵀy` by back substitution (`numerics.solve_triangular`).
Works on X directly, so its error grows with κ(X), not κ(X)².

- **Arguments:** as `solve_normal`.
- **Returns:** `β`, `(p,)`.
- **Raises:** `np.linalg.LinAlgError` if `p > n`, or if some `|R_jj|` is
  at most `p · eps · max|R_jj|` (X is rank-deficient to working precision,
  so back substitution would divide by round-off).

#### `solve_svd(X, y, rcond=None)`

Factorises `X = U S Vᵀ` (thin SVD) and returns `β = V S⁺ Uᵀy`, where `S⁺`
inverts the singular values above `rcond · s_max` and zeroes the rest. For a
full-rank X this is the least-squares solution; for a rank-deficient X,
including `p > n`, it is the **minimum-norm** least-squares solution, which
is what the double-descent figure plots.

- **Arguments:** `X`, `y` as above; `rcond`, the relative cutoff for small
  singular values, default `max(n, p) · machine epsilon` (NumPy's
  `lstsq` default).
- **Returns:** `(β, rank, s)`: the `(p,)` solution, the number of singular
  values kept, and all singular values, largest first.
- **Raises:** nothing beyond NumPy's own errors on non-finite input.

#### `LinearRegression` (class)

Ordinary least squares, minimising `½·mean((Xβ + b − y)²)`, solved in
closed form by the chosen solver.

- `__init__(solver="svd", fit_intercept=True, rcond=None)`: `solver` is
  `"normal"`, `"qr"` or `"svd"`; `rcond` is passed to `solve_svd` and
  ignored otherwise. Raises `ValueError` for an unknown solver.
- `fit(X, y)`: centres the data, calls the chosen solver, sets `coef_`,
  `intercept_`, `rank_` and `singular_values_`, and returns `self`.
  Raises what the solver raises.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_check_Xy(X, y)` | Converts to float arrays and checks shapes; shared by every Module 1 `fit` |
| `LinearModel._check_fitted()` | Raises `RuntimeError` if `coef_` is not set |

### Classes and data structures

Fitted attributes of `LinearRegression` (scikit-learn's trailing-underscore
convention: set by `fit`, absent before it):

| Field | Type | Meaning |
|---|---|---|
| `coef_` | `(p,)` float | Slope β |
| `intercept_` | float | `ȳ − x̄ᵀβ`, or `0.0` without an intercept |
| `rank_` | int | Numerical rank of the centred X (from the SVD; for the other solvers, `p` if they succeed) |
| `singular_values_` | `(min(n, p),)` float or `None` | Singular values of the centred X; `None` unless `solver="svd"` |

Invariant between calls: `predict` depends only on `coef_` and
`intercept_`, so refitting replaces the model completely.

### Contracts

- Inputs are never modified; `center_data` returns copies.
- The loss convention is an average, `½·mean(residual²)`, matching
  `mlfs.core.optim`. It does not change the OLS solution, but it fixes the
  scale of the loss reported by `lms.py`.
- No explicit inverse is formed anywhere.
- `p > n` works only with `solver="svd"`; the other two raise
  `LinAlgError` rather than return a wrong answer.

### Dependencies

NumPy; `mlfs.core.numerics` (`cholesky_solve`, `solve_triangular`);
`mlfs.core.metrics.r2_score`. Used by `lms.py`, `ridge.py`, `lasso.py`,
`lwr.py` (the `LinearModel` base and `center_data`) and by the Module 1
experiment.

## Tests

`tests/test_ols.py`. Shared synthetic data (planned fixtures in
`tests/conftest.py`, all from the seeded `rng`): a well-conditioned problem
(`n=200, p=5`, Gaussian X, noise 0.1, nonzero intercept), an ill-conditioned
one, and a wide one (`n=20, p=50`). The ill-conditioned X is built as
`U diag(s) Vᵀ` with random orthonormal `U`, `V` and singular values
log-spaced from 1 to 1e-6, so its columns are nearly collinear. Scaling the
columns alone is not enough: the Cholesky solve is almost unaffected by
column scaling, and the test would show no difference. Its target is
noiseless, `y = Xβ`, because with noise the least-squares answer itself
moves by about κ² times the residual and hides the solver error.

1. **Gradient check.** On the well-conditioned data, the analytic gradient
   `Xᵀ(Xβ − y)/n` of the OLS loss passes `check_grad` at a random β, and at
   each solver's answer the gradient norm is below 1e-10 (the normal
   equations hold).
2. **Agreement with scikit-learn.** For each of the three solvers,
   `coef_` and `intercept_` match `sklearn.linear_model.LinearRegression`
   to `atol=1e-6`, with and without an intercept.
3. **Invariants.**
   - The residual is orthogonal to the columns: `‖Xcᵀ(y − ŷ)‖ ≤ 1e-8`.
   - With an intercept, the residuals sum to zero.
   - Conditioning: on the ill-conditioned data, QR and SVD recover the true
     β to a relative error at least 1000× smaller than the normal equations
     (a NumPy sketch gives about 1e-5 for the normal equations and 1e-11
     for QR and SVD at κ = 1e6). This is the "compare conditioning" check
     in `BUILD_PLAN.md`.
   - Minimum norm: on the wide data, the SVD solution fits the training
     data exactly (residual below 1e-8), equals `np.linalg.pinv(Xc) @ yc`,
     and has a smaller norm than the same solution plus any vector from the
     null space of X.
4. **Errors.** `solve_normal` and `solve_qr` raise `LinAlgError` on the
   wide data; an unknown solver raises `ValueError`; `predict` before `fit`
   raises `RuntimeError`; `X` and `y` are not modified by `fit`.

## Code walkthrough

*Added after implementation.*
