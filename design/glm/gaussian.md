# `mlfs/glm/gaussian.py`

Status: Walkthrough done
Module: 2, GLMs (follow-up: OLS as a GLM)
Derivation: `notes/glm.md` (notes 3.1, the Gaussian as an exponential
family; 3.2.1, ordinary least squares as a GLM)

## Purpose

Show in code that ordinary least squares is a GLM (notes 3.2.1): the
Gaussian family with unit variance and the identity link, fitted by the
same `GLM` machinery as logistic, softmax and Poisson regression. The test
that its coefficients equal `mlfs.linear.LinearRegression`'s to `1e-8` is
the point of the file. It makes the equivalence checkable without changing
the module structure.

The family, with `σ² = 1` (notes 3.1 sets it to 1 because it does not
change `θ`):

| Piece | Gaussian(μ, 1) |
|---|---|
| Natural parameter | `η = μ` |
| `T(y)` | `y` |
| `a(η)` | `η²/2` |
| `∇a(η)` (response) | `η` (identity) |
| `∇²a(η)` (IRLS weight) | `1` |
| Canonical link | identity, `g(μ) = μ` |
| `b(y)` | `exp(−y²/2) / √(2π)` |

With these, the base class's loss is `mean(η²/2 − yη)`, which is
`mean ½(y − θᵀx)²` minus the constant `mean(y²)/2` (the `θ`-free part of
`log b(y)`, which the base loss leaves out). It has the same minimiser,
gradient and Hessian as the notes' least-squares cost `J(θ)` divided by `n`. The Hessian `AᵀA/n` does not
depend on `θ`, so Newton (IRLS with unit weights) solves the normal
equations in **one** step from any start.

**Why it doesn't replace `linear/ols.py`.** `LinearRegression` stays the
model for least squares. It has the closed-form solvers (normal
equations, QR and minimum-norm SVD) and it handles rank-deficient and
`p > n` problems, which this model does not. Its Newton step needs a
positive definite `AᵀA`. This file is the bridge between the two modules,
not a replacement. Following the no-cross-package-imports rule, `glm`
imports nothing from `linear`. Only the test imports both.

Callers: `tests/test_gaussian.py`.

Out of scope: estimating `σ²` (a dispersion parameter, which does not
change `θ`; `GLM` has none), non-identity links (log-normal, inverse), and
rank-deficient designs (use `linear.LinearRegression(solver="svd")`).
`tests/test_glm_base.py` keeps its own test-only Gaussian family, so the
base tests do not depend on a model file.

## Structures

### Notation

| Code | Notes (1.1, 3.1, 3.2.1) | Meaning |
|---|---|---|
| `predict(X)`, `predict_mean(X)` | `hθ(x) = θᵀx = μ` | Predicted mean |
| `decision_function(X)` | `η = θᵀx` | Same as the prediction (identity link) |
| `loss_history_` | `J(θ)/n − mean(y²)/2` | `mean ½(y − θᵀx)²` minus a constant (+ penalty) |
| `log_base_measure` | `log b(y) = −y²/2 − ½ log 2π` | |
| `alpha` | `λ` (9.1) | L2 penalty on the averaged loss |

### Public interface

```python
class Gaussian(ExponentialFamily):
    n_outputs = 1

class GaussianRegression(GLM):
    def __init__(self, solver="newton", alpha=0.0, fit_intercept=True,
                 max_iter=None, tol=None, lr=1.0, line_search=True): ...
    # inherited: fit, decision_function, predict_mean, log_likelihood
    def predict(self, X) -> np.ndarray: ...     # (n,)
    def score(self, X, y) -> float: ...         # R²
```

### Class and function reference

#### `Gaussian` (class)

The unit-variance Gaussian written as an exponential family (table
above). It works on `(n, 1)` arrays, per the `ExponentialFamily` contract.

- `sufficient_stat(y)`: `y[:, None]` as floats.
- `log_partition(eta)`: `η²/2`, shape `(n,)`.
- `mean(eta)`: `η` (a copy): the identity response.
- `covariance(eta)`: ones, shape `(n, 1, 1)`.
- `link(mu)`: `μ` (a copy). It is defined for every real `μ`, so unlike the
  other families it never raises.
- `log_base_measure(y)`: `−y²/2 − ½ log(2π)`, shape `(n,)`.

#### `GaussianRegression` (class)

Least-squares linear regression as a `GLM` with the `Gaussian` family.

- `__init__(...)`: the `GLM` arguments, unchanged. The default solver is
  Newton, which converges in one iteration.
- `fit(X, y, theta0=None)`: inherited. The default start sets the intercept
  to `ȳ` (`link(mean(y))`) and the slopes to zero.
- `predict(X)`: `θᵀx`, shape `(n,)`, the same as `predict_mean`.
- `score(X, y)`: `R²` of `predict`, via `mlfs.core.metrics.r2_score`, the
  same as `LinearRegression.score`.
- `log_likelihood(X, y)`: inherited. It is the mean Gaussian log-density
  with `σ = 1`, `mean(−½(y − θᵀx)² − ½ log 2π)`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `GaussianRegression._targets(y, fitting)` | Returns `y` as a float `(n,)` copy; raises `ValueError` if `y` is not 1-D or not finite |
| `GaussianRegression._make_family()` | Returns `Gaussian()` |

`_store` is the base default.

### Classes and data structures

The fitted attributes are the `GLM` ones in `design/glm/base.md`, with `coef_`
`(p,)` and `intercept_` a float.

### Contracts

- **Penalty mapping.** Up to the constant above, the loss is
  `(1/2n)‖y − Aθ‖² + (α/2)‖w‖²`.
  Multiplying by `2n` gives `‖y − Aθ‖² + α·n‖w‖²`, so this model with
  `alpha` equals `linear.Ridge(alpha=α·n)` and scikit-learn's
  `Ridge(alpha=α·n)`. That's the same `n`-scaling as the `Ridge` row of the
  table in `design/README.md`. (`linear.Lasso`'s `(1/2n)` convention is
  what this loss has.)
- **Full column rank.** With `alpha = 0` Newton needs `AᵀA` positive
  definite. On a rank-deficient design, `optim.Newton` adds a growing ridge
  until Cholesky succeeds and returns one of the many minimisers, not the
  minimum-norm one. This contract is documented, not tested. For those
  problems use `LinearRegression(solver="svd")`.
- Inputs are never modified.

### Dependencies

NumPy; `mlfs.glm.base` (`ExponentialFamily`, `GLM`); `mlfs.core.metrics`
(`r2_score`). It imports nothing from `mlfs.linear` and none of the other
`glm` model files.

## Tests

`tests/test_gaussian.py` (no other package has a `gaussian.py`, so the
short name applies). It uses the shared `reg_data` fixture (`n = 200`,
`p = 5`) unless stated.

1. **Gradient check.**
   - The family: `Gaussian.mean` passes `check_grad` as the gradient of
     `Σ log_partition`, and `covariance` is the derivative of `mean`
     (ones).
   - The loss: `nll_objective(Gaussian(), A, T, alpha, fit_intercept)`
     passes `check_grad` for `alpha` in `{0, 0.1}` and `fit_intercept` in
     `{True, False}`, and its Hessian equals `AᵀA/n + α·diag(mask)`
     exactly (to `1e-12`), whatever `θ` is.
2. **Agreement with OLS (the point of the file).** With `alpha = 0`,
   Newton's `coef_` and `intercept_` match
   `mlfs.linear.LinearRegression` to `1e-8`, with and without an intercept,
   for each of its solvers (`"normal"`, `"qr"`, `"svd"`), and `predict` and
   `score` match too. Newton takes exactly **one** iteration. GD with line
   search and `tol=1e-10` matches to `1e-6`.
3. **Agreement with ridge.** With `alpha` in `{0.01, 1}`, `coef_` and
   `intercept_` match `mlfs.linear.Ridge(alpha=alpha·n)` and
   `sklearn.linear_model.Ridge(alpha=alpha·n)` to `1e-8`.
4. **Invariants.**
   - **The loss is the least-squares cost up to a constant.** At the fit,
     `loss_history_[-1] + mean(y²)/2` equals `½·mean((y − predict(X))²)`,
     to `1e-12`.
   - **The log-likelihood.** `log_likelihood(X, y)` equals
     `−½ mean((y − predict(X))²) − ½ log 2π`, to `1e-12`.
   - **One Newton step from anywhere.** From a random `theta0`, Newton
     lands on the OLS solution in one iteration.
   - **Default start.** The intercept is `ȳ` and the intercept entry of the
     gradient there is zero, to `1e-12`.
   - **Family identities.** `link(mean(η)) = η` exactly, and
     `∫ b(y) exp(ηy − a(η)) dy = 1`, checked by a trapezoid rule on
     `[η − 12, η + 12]` to `1e-8`.
5. **Behaviour.** NaN or 2-D `y` raises `ValueError`; prediction before
   `fit` raises `RuntimeError`; inputs are not modified.

## Code walkthrough

### `Gaussian`

```python
sufficient_stat(y) = y[:, None]
log_partition(η)   = η[:, 0]² / 2
mean(η)            = copy of η                 # identity response
covariance(η)      = ones((n, 1, 1))
link(μ)            = copy of μ                 # identity link
log_base_measure(y)= −y²/2 − ½ log 2π
```

Six one-liners, like the other families. `mean` and `link` return copies,
so the caller can't alias the optimiser's arrays.

### `GaussianRegression`

- `_targets` returns a float copy of `y` after checking that it is 1-D and
  finite. It doesn't learn anything about labels.
- `_make_family()` returns `Gaussian()`; `_store` is the base default.
- `predict` is `predict_mean`; `score` is `r2_score`, as in
  `LinearRegression.score`.

### Why Newton takes exactly one step

`nll_objective` with this family gives the gradient `Aᵀ(Aθ − y)/n` and the
Hessian `AᵀA/n`, whatever `θ` is. So the Newton step from any `θ₀` is
`θ₀ − (AᵀA)⁻¹Aᵀ(Aθ₀ − y) = (AᵀA)⁻¹Aᵀy`, the normal-equations solution.
On the second iteration the Newton decrement is at round-off level, so
`optim.Newton` stops with `n_iter_ = 1`. The test also starts from
`100 × N(0, 1)` to show this.

### What the tests show

- **OLS.** `coef_` and `intercept_` match `linear.LinearRegression` to
  `1e-8` for all three of its solvers, with and without an intercept, and
  Newton takes one iteration every time.
- **Ridge.** With `alpha`, the fit matches both `linear.Ridge(α·n)` and
  scikit-learn's `Ridge(α·n)` to `1e-8`.
- **No cross-package import.** A test parses every file in `mlfs/glm/` and
  fails if any of them imports `mlfs.linear`.

### Changes from the design

- **The loss is least squares up to a constant, not equal to it.** The
  first draft of this doc said `loss_history_` was `mean ½(y − θᵀx)²`. The
  base loss is `mean(a(η) − yη)`, which differs from that by `mean(y²)/2`,
  the `θ`-free part of `log b(y)`. The doc and the test now say so.
- **Base fix found here.** `GLM.predict_mean` read `self.family` before
  checking that the model was fitted, so calling it before `fit` raised
  `AttributeError` instead of `RuntimeError`. That affected every GLM's
  `predict`/`predict_proba`. `predict_mean` now computes `η` (which runs
  the fitted check) first, and `tests/test_glm_base.py` covers it.
- **Extra test:** `test_glm_does_not_import_linear`, which turns the
  no-cross-package-imports rule into a test.
