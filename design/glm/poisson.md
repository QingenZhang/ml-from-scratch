# `mlfs/glm/poisson.py`

Status: Walkthrough done
Module: 2, GLMs (optional: cut first if the module overruns)
Derivation: `notes/glm.md` (notes 3.1 and 3.2; the notes name the Poisson
as an exponential family and leave the details to the problem set)

## Purpose

Poisson regression for count data: `y | x ~ Poisson(λ)` with
`log λ = θᵀx`, the store-visitor example that opens notes 3.2. It is the
third family on the same base class, and the one that shows why the base
needs care that logistic regression does not: the response `exp(η)` is
unbounded, so the loss has no global smoothness constant, a fixed GD step
that works near the optimum can overflow far from it, and the starting
point matters.

The family:

| Piece | Poisson(λ) |
|---|---|
| Natural parameter | `η = log λ` |
| `T(y)` | `y` |
| `a(η)` | `eη` |
| `∇a(η)` (response) | `eη = λ` |
| `∇²a(η)` (IRLS weight) | `eη`, unbounded |
| Canonical link | `log μ` |
| `b(y)` | `1 / y!` |

Callers: `tests/test_poisson.py`.

Out of scope: exposure offsets (`log t` added to `η`), overdispersion
(negative binomial, quasi-Poisson), zero inflation, and non-integer
targets beyond what the maths allows (non-negative reals are accepted, as
in scikit-learn, but `log_likelihood` then uses `lgamma(y + 1)`).

## Structures

### Notation

| Code | Notes (3.1, 3.2) | Meaning |
|---|---|---|
| `predict(X)` | `λ = E[y \| x]` | Expected count |
| `decision_function(X)` | `η = log λ = θᵀx` | |
| `log_base_measure` | `log b(y) = −log y!` | |

### Public interface

```python
class Poisson(ExponentialFamily):
    n_outputs = 1

class PoissonRegression(GLM):
    def __init__(self, solver="newton", alpha=0.0, fit_intercept=True,
                 max_iter=None, tol=None, lr=1.0, line_search=True): ...
    # inherited: fit, decision_function, predict_mean, log_likelihood
    def predict(self, X) -> np.ndarray: ...            # (n,) expected counts
    def score(self, X, y) -> float: ...                # D², fraction of deviance explained

def mean_poisson_deviance(y, mu) -> float
```

### Class and function reference

#### `Poisson` (class)

The Poisson distribution as an exponential family (table above), on
`(n, 1)` arrays.

- `sufficient_stat(y)`: `y[:, None]`, for counts already checked by
  `PoissonRegression._targets`.
- `log_partition(eta)`, `mean(eta)`: `exp(η)`. Computed under
  `np.errstate(over="ignore")`, so an overflowing trial step gives `inf`
  without a warning, and `optim`'s line search rejects it as a failed
  step.
- `covariance(eta)`: `exp(η)`, shape `(n, 1, 1)`.
- `link(mu)`: `log μ`. Raises `ValueError` unless `μ > 0`, which in `fit`
  means all-zero targets (then the intercept-only MLE is `−∞`).
- `log_base_measure(y)`: `−log(y!)`, computed as `−lgamma(y + 1)` with
  `math.lgamma` vectorised over the array (NumPy has no `gammaln`, and
  SciPy is not a dependency).

#### `PoissonRegression` (class)

Poisson regression as a `GLM` with the `Poisson` family.

- `__init__(...)`: the `GLM` arguments, unchanged. GD keeps
  `line_search=True` by default; with a fixed step there is no safe `lr`
  for every problem (see Contracts).
- `fit(X, y, theta0=None)`: inherited. The default start sets the
  intercept to `log(mean(y))`, the intercept-only MLE. From all zeros
  (`λ = 1` everywhere) on data with a mean count of 50, the model starts
  on the wrong scale; starting at `log ȳ` gets the scale right before the
  first step, so GD needs fewer iterations.
- `decision_function(X)`: inherited; `log λ`, `(n,)`.
- `predict_mean(X)`, `predict(X)`: the expected count `λ = exp(θᵀx)`,
  `(n,)`.
- `score(X, y)`: `D² = 1 − D(y, λ̂) / D(y, ȳ)`, the fraction of Poisson
  deviance explained, which is what scikit-learn's `PoissonRegressor.score`
  returns. 1 is perfect, 0 is no better than predicting the mean.
- `log_likelihood(X, y)`: inherited, including `−log y!`.

#### `mean_poisson_deviance(y, mu)`

The mean Poisson deviance `2·mean(y log(y/μ) − y + μ)`, with
`y log(y/μ) = 0` when `y = 0`. Half of it differs from the loss
`mean(μ − yη)` only by a constant in `θ`, which is why the penalty mapping
to scikit-learn is the identity (Contracts). Public because `score` and
the tests both use it, and it matches
`sklearn.metrics.mean_poisson_deviance`.

- **Arguments:** `y`, `(n,)` non-negative; `mu`, `(n,)` positive.
- **Returns:** a float.
- **Raises:** `ValueError` on mismatched shapes, negative `y` or
  non-positive `mu`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `PoissonRegression._targets(y, fitting)` | Returns `y` as float `(n,)`; raises `ValueError` if `y` is not 1-D or any value is negative or non-finite; no label learning |
| `PoissonRegression._make_family()` | Returns `Poisson()` |

`_store` is the base default (it handles `fit_intercept=False`).

### Classes and data structures

Fitted attributes are the `GLM` ones in `design/glm/base.md`, with
`coef_` `(p,)` and `intercept_` a float.

### Contracts

- **Penalty mapping to scikit-learn.** `PoissonRegressor` minimises
  `(1/2n)·Σ deviance + (α_sk/2)‖w‖²`. Half the mean deviance equals this
  file's loss plus a constant, so `α_sk = α`, no scaling.
- **No global step-size bound.** The Hessian `AᵀWA/n` with
  `W = diag(exp(η))` grows without bound with `θ` (shifting the intercept
  by `c` multiplies it by `eᶜ`), so unlike logistic regression there is no
  single `L` with `lr < 2/L` guaranteeing descent everywhere. That is why
  GD's line search is on by default. With `line_search=False` convergence
  depends on the start, and if the loss overflows `optim` raises
  `FloatingPointError`.
- Targets are counts or non-negative reals; predictions are always
  positive.

### Dependencies

NumPy and the standard library's `math.lgamma`; `mlfs.glm.base`
(`ExponentialFamily`, `GLM`). It imports neither classifier.

## Tests

`tests/test_poisson.py`, on the `count_data` fixture (`n = 500`, `p = 5`,
`X` scaled by 0.3, counts from `Poisson(exp(Xw + 1))`) unless stated.

1. **Gradient check.**
   - The family: `Poisson.mean` passes `check_grad` as the gradient of
     `Σ log_partition`; `covariance` matches the numerical derivative of
     `mean`.
   - The loss: `nll_objective(Poisson(), A, T, alpha)` passes
     `check_grad` at a random `θ` for `alpha` in `{0, 0.1}` and
     `fit_intercept` in `{True, False}`, and its
     Hessian matches the numerical Jacobian of the gradient to `1e-6`.
2. **Agreement with scikit-learn.** For `alpha` in `{0, 0.01, 1}`, with and
   without an intercept, Newton's `coef_` and `intercept_` match
   `sklearn.linear_model.PoissonRegressor(alpha=alpha,
   solver="newton-cholesky", tol=1e-12, max_iter=10_000)` to `atol=1e-6`
   (the prototype agreed to about `5e-10`), and `score` matches
   `PoissonRegressor.score` to `1e-8`. `mean_poisson_deviance` matches
   `sklearn.metrics.mean_poisson_deviance` to `1e-12`, including on `y`
   with zeros. GD with line search matches to `atol=1e-5`.
3. **Invariants.**
   - **Newton converges in under 10 iterations** for every `alpha` above,
     from both the default start and all zeros.
   - **The log-likelihood never decreases**: `loss_history_` is
     non-increasing for Newton and for GD with line search.
   - **The start matters for GD**: from the default start GD with line
     search needs fewer iterations than from all zeros, on data with mean
     count above 20 (intercept 3).
   - **Default start.** At the default start (intercept `log ȳ`, slopes
     zero) the gradient's intercept entry is zero to `1e-12`.
   - **Unbounded curvature**: with `alpha = 0`, the Hessian at `θ` with
     the intercept shifted by `c` equals `eᶜ` times the Hessian at `θ`, to
     `1e-10` relative, for `c` in `{−2, 1, 3}`. This is the exact reason no
     fixed step is safe everywhere.
   - **Score identity**: `score` on the training data equals
     `1 − mean_poisson_deviance(y, predict(X)) /
     mean_poisson_deviance(y, full(ȳ))`. With `alpha = 1e4` the slopes
     are all but zero and `|score| < 1e-4` (not exactly 0, since the
     slopes are only shrunk, not removed).
   - **Family identities**: `link(mean(η)) = η`; `Σ_{y=0}^{200}
     exp(log b(y) + ηy − a(η)) = 1` to `1e-12` for `η` in `[−2, 3]`.
4. **Behaviour.** Negative or NaN targets raise `ValueError`; all-zero
   targets raise `ValueError` (from `link`) with the default start;
   non-integer non-negative targets are accepted; `predict` is positive;
   inputs are not modified.

## Code walkthrough

### `Poisson`

```python
sufficient_stat(y) = y[:, None]
log_partition(η)   = exp(η[:, 0])            # under errstate(over="ignore")
mean(η)            = exp(η)
covariance(η)      = mean(η)[:, :, None]
link(μ)            = log μ                    # raises unless μ > 0
log_base_measure(y)= −lgamma(y + 1)           # math.lgamma, vectorised
```

An overflowing trial step gives `inf` silently; `optim`'s backtracking
counts a non-finite trial loss as a failed step and halves it.
`np.vectorize(math.lgamma)` stands in for SciPy's `gammaln`, which is
fine at these sizes.

### `mean_poisson_deviance`

Checks shapes and signs, then computes `y·log(y/μ)` only where `y > 0`
(zero elsewhere), so `y = 0` never produces `0·log 0`.

### `PoissonRegression`

- `_targets` returns `y` as a float copy after rejecting non-1-D,
  non-finite or negative values. All-zero targets pass `_targets` and are
  rejected by `link(0)` when `fit` builds the default start.
- `predict` is `predict_mean`.
- `score` validates `y`, then returns `1 − D(y, λ̂)/D(y, ȳ)`.

### What the tests show

- **scikit-learn agreement.** Newton matches `PoissonRegressor` to about
  `2e-16` for every `alpha`, with and without an intercept, and `score`
  matches too. GD with line search needs 79, 78 and 19 iterations.
- **Unbounded curvature.** Shifting the intercept by `c` multiplies the
  Hessian by exactly `eᶜ`.
- **The start matters for GD.** With mean count above 20, GD from
  `log ȳ` needs fewer iterations than GD from all zeros.
- **Newton from all zeros** with `alpha = 1` is the case that exposed the
  float64 stopping limit described in `design/glm/base.md`
  ("`converged_` for Newton").

### Changes from the design

- None in the interface. The "Newton converges from all zeros" test
  depends on the `converged_` rule added to `GLM.fit` (see
  `design/glm/base.md`, Changes from the design).
