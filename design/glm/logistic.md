# `mlfs/glm/logistic.py`

Status: Walkthrough done
Module: 2, GLMs
Derivation: `notes/glm.md` (notes 2.1 logistic regression, 2.4 Newton's
method, 3.1 the Bernoulli as an exponential family, 3.2.2 logistic
regression as a GLM)

## Purpose

Binary logistic regression, `P(y = 1 | x) = g(θᵀx)` with `g` the sigmoid,
fitted by maximum likelihood. This file only describes the **Bernoulli
family** (notes 3.1); the loss, its gradient and Hessian, and the three
solvers come from `GLM` in `base.py`. That split is the point of Module 2:
the gradient `(y − h(x))x` of notes eq. 2.2, which looks exactly like the
LMS rule, falls out of the base class's generic `X̃ᵀ(μ − y)/n` once the
family says `μ = sigmoid(η)`.

The family, in the notes' notation:

| Piece | Bernoulli(φ) |
|---|---|
| Natural parameter | `η = log(φ / (1 − φ))` |
| `T(y)` | `y` |
| `a(η)` | `log(1 + eη)` |
| `∇a(η)` (response) | `sigmoid(η) = φ` |
| `∇²a(η)` (IRLS weight) | `φ(1 − φ)`, at most `1/4` |
| Canonical link | `logit(μ) = log(μ / (1 − μ))` |
| `b(y)` | `1` |

Callers: `tests/test_logistic.py`, the experiment
`experiments/glm_newton_vs_gd.py`, and Module 3, whose learning-curve
figure compares GDA and naive Bayes against logistic regression.

Out of scope: multiclass labels (that is `softmax.py`; this class raises
on three or more classes rather than silently doing one-vs-rest), class
weights, L1 penalties, and the perceptron of notes 2.2 (a stretch item in
`BUILD_PLAN.md`).

## Structures

### Notation

| Code | Notes (2.1, 2.4) | Meaning |
|---|---|---|
| `Bernoulli.mean`, `numerics.sigmoid` | `g(z)` | Logistic function |
| `predict_mean(X)` | `hθ(x)` | `P(y = 1 \| x; θ)` |
| `log_likelihood(X, y)` | `ℓ(θ)/n` (eq. 2.1) | Averaged log-likelihood |
| `decision_function(X)` | `θᵀx` (the logit `t`) | |
| `solver="newton"` | Newton-Raphson / Fisher scoring (2.4) | Same iteration |

### Public interface

```python
class Bernoulli(ExponentialFamily):
    n_outputs = 1

class LogisticRegression(GLM):
    def __init__(self, solver="newton", alpha=0.0, fit_intercept=True,
                 max_iter=None, tol=None, lr=1.0, line_search=True): ...
    # inherited: fit, decision_function, predict_mean, log_likelihood
    def predict_proba(self, X) -> np.ndarray: ...   # (n, 2)
    def predict(self, X) -> np.ndarray: ...         # (n,) labels from classes_
    def score(self, X, y) -> float: ...             # accuracy
```

### Class and function reference

#### `Bernoulli` (class)

The Bernoulli distribution written as an exponential family (table above).
Every method takes and returns `(n, 1)` arrays, per the `ExponentialFamily`
contract.

- `sufficient_stat(y)`: `y[:, None]` as floats, for `y` already encoded
  as 0/1 by `LogisticRegression._targets` (the family does not re-check
  it).
- `log_partition(eta)`: `log(1 + eη)`, computed as `−log_sigmoid(−η)` from
  `mlfs.core.numerics`, so `η = ±1000` gives `1000` and `0` instead of
  `inf` and `0`.
- `mean(eta)`: `numerics.sigmoid(η)`, stable for large `|η|`.
- `covariance(eta)`: `σ(1 − σ)` with `σ = sigmoid(η)`, shape `(n, 1, 1)`.
- `link(mu)`: `log(μ) − log(1 − μ)`. Raises `ValueError` if `μ` is not
  strictly inside `(0, 1)`, which is what happens when the training labels
  are all one class (then the intercept-only MLE is at infinity).
- `log_base_measure(y)`: zeros `(n,)`.

#### `LogisticRegression` (class)

Binary logistic regression as a `GLM` with the `Bernoulli` family.

- `__init__(...)`: the `GLM` arguments, unchanged. The default solver is
  Newton (IRLS).
- `fit(X, y, theta0=None)`: inherited. Through `_targets` it learns
  `classes_` with `core.validation.encode_labels` and requires exactly two classes;
  `classes_[1]` is the positive class, as in scikit-learn.
- `decision_function(X)`: inherited; the logit `θᵀx`, shape `(n,)`.
- `predict_mean(X)`: inherited; `P(y = classes_[1] | x)`, shape `(n,)`.
- `predict_proba(X)`: the two columns `[1 − p, p]`, shape `(n, 2)`, in the
  order of `classes_`.
- `predict(X)`: `classes_[1]` where the logit is positive, else
  `classes_[0]`. Thresholding the logit at 0 rather than the probability at
  0.5 avoids a rounding tie and is the same rule.
- `score(X, y)`: accuracy of `predict`, via `mlfs.core.metrics.accuracy_score`.
- `log_likelihood(X, y)`: inherited; notes eq. 2.1 divided by `n`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `LogisticRegression._targets(y, fitting)` | Encodes labels to 0/1 with `encode_labels` (fitting) or by lookup in `classes_` (predicting), returning `(n,)` ints; raises `ValueError` unless there are exactly two classes, or on an unseen label |
| `LogisticRegression._make_family()` | Returns `Bernoulli()` |

`_store` is the base default (`coef_ = Θ[1:, 0]` and `intercept_ = Θ[0, 0]`
with an intercept; `coef_ = Θ[:, 0]` and `intercept_ = 0.0` without).

### Classes and data structures

Fitted attributes, beyond the `GLM` ones in `design/glm/base.md`:

| Field | Type | Meaning |
|---|---|---|
| `classes_` | `(2,)` | The two labels, sorted; `classes_[1]` is the positive class |
| `coef_` | `(p,)` float | Slopes. scikit-learn stores `(1, p)`; the tests compare with `sk.coef_[0]` |
| `intercept_` | float | `θ₀` |

### Contracts

- **Penalty mapping to scikit-learn.** This file minimises
  `mean NLL + (α/2)‖w‖²`. scikit-learn minimises `Σ NLL + (α_sk/2)‖w‖²`
  (from version 1.10, where `alpha` replaced `C`; before 1.10,
  `C = 1/α_sk`). So `α_sk = α·n`, or `C = 1/(α·n)` on older versions, and
  `alpha = 0` is `C = ∞`. The tests build the reference model with the
  shared `sk_logistic` fixture in `tests/conftest.py` (added by the
  Module 1 cleanup), passing `C = 1/(α·n)` or `C = np.inf`; the fixture
  turns that into `alpha` on scikit-learn 1.10 and later, where `C` is
  deprecated, and CI installs the newest release.
- **The unpenalised MLE needs overlapping classes.** On linearly separable
  data with `alpha = 0` the likelihood keeps increasing as `‖θ‖ → ∞`: GD
  never stops and Newton's steps grow. Nothing in the code prevents this
  (it is the maths, and the gate's "predict" step can use it); the tests
  use overlapping classes or `alpha > 0`.
- The intercept is never penalised.

### Dependencies

NumPy; `mlfs.glm.base` (`ExponentialFamily`, `GLM`); `mlfs.core.validation` (`encode_labels`, `lookup_labels`);
`mlfs.core.numerics` (`sigmoid`, `log_sigmoid`); `mlfs.core.metrics`
(`accuracy_score`). It imports neither `softmax.py` nor `poisson.py`.

## Tests

`tests/test_logistic.py`, on the `binary_data` fixture (`n = 500`, `p = 5`,
overlapping classes) unless stated.

1. **Gradient check.**
   - The family: `Bernoulli.mean` passes `check_grad` as the gradient of
     `Σ log_partition` at random `η`, and `covariance` matches the
     numerical derivative of `mean`.
   - The loss: `nll_objective(Bernoulli(), A, T, alpha, fit_intercept)`
     passes `check_grad` at a random `θ` for `alpha` in `{0, 0.1}` and
     `fit_intercept` in `{True, False}`, and its gradient equals the
     notes' eq. 2.2 summed over examples, negated and divided by `n`,
     `−Σ (yᵢ − hθ(xᵢ))xᵢ / n` (plus the penalty), computed directly.
   - The notation mapping: one GD step with `lr` and `line_search=False`
     equals one step of the notes' batch gradient ascent
     `θ := θ + α∇ℓ(θ)` with `α = lr/n`, to `1e-12`.
2. **Agreement with scikit-learn.** For `alpha` in `{0, 0.01, 1}`, with and
   without an intercept, `coef_` and `intercept_` from Newton match
   `sklearn.linear_model.LogisticRegression(solver="newton-cholesky",
   tol=1e-12)` with the mapped penalty to `atol=1e-6`, and `predict_proba`
   to `atol=1e-8`. GD with line search matches to `atol=1e-5`.
   (A prototype of the planned code agreed with scikit-learn to about
   `2e-8` for Newton, so `1e-6` leaves room.)
3. **Invariants.**
   - **Newton converges in under 10 iterations** on `binary_data`, for
     every `alpha` above (the plan's check; the prototype took 3 to 6).
   - **The log-likelihood never decreases**: `loss_history_` is
     non-increasing for Newton and for GD with line search.
   - **GD's step-size bound.** `∇²a ≤ 1/4`, so the loss is `L`-smooth with
     `L = λ_max(AᵀA)/(4n) + α`. GD with a fixed `lr = 1.9/L` and no line
     search has a non-increasing `loss_history_`.
   - **Newton is IRLS.** One Newton step from a random `θ` with
     `alpha = 0`, `line_search=False`, equals the weighted least-squares
     solution `(AᵀWA)⁻¹AᵀWz` with `W = diag(μ(1 − μ))` and working response
     `z = Aθ + (y − μ)/(μ(1 − μ))`, to `1e-10`.
   - **Newton beats GD on iterations**: on the same data and start,
     `n_iter_` for Newton is below a tenth of GD's.
   - **Default start.** At the default start (intercept `logit(ȳ)`,
     slopes zero) the gradient's intercept entry is zero to `1e-12`.
   - **Family identities.** `link(mean(η)) = η` to `1e-10` for `η` in
     `[−30, 30]`; `Σ_{y∈{0,1}} b(y)exp(ηy − a(η)) = 1`; `log_partition` is
     finite at `η = ±1000`.
   - **Separable data** with `alpha = 0`: GD with line search makes
     `‖coef_‖` keep growing with `max_iter` (100, 1000, 10 000 give
     increasing norms), the non-existence of the MLE made visible.
4. **Behaviour.** String labels work and `predict` returns them;
   `classes_` is sorted; one class or three classes raise `ValueError`; an
   unseen label in `score` raises `ValueError`; `predict_proba` rows sum to
   1; `predict` agrees with `predict_proba[:, 1] > 0.5`; `score` equals
   `accuracy_score(y, predict(X))`; inputs are not modified.

## Code walkthrough

### `Bernoulli`

```python
sufficient_stat(y) = y[:, None]
log_partition(η)   = −log_sigmoid(−η)        # log(1 + e^η), finite at ±1000
mean(η)            = sigmoid(η)
covariance(η)      = (σ(1 − σ))[:, :, None]
link(μ)            = log μ − log1p(−μ)        # raises unless 0 < μ < 1
```

Five one-liners: everything else is inherited. `log1p(−μ)` is used for
`log(1 − μ)` because it is accurate when `μ` is small.

### `LogisticRegression`

- `_targets(y, fitting=True)` calls `encode_labels`, requires exactly two
  classes (and suggests `SoftmaxRegression` for more), stores `classes_`
  and returns the 0/1 indices. With `fitting=False` it calls
  `core.validation.lookup_labels`.
- `_make_family()` returns `Bernoulli()`; `_store` is the base default.
- `predict_proba` stacks `[1 − p, p]` from `predict_mean`.
- `predict` thresholds the logit at 0 and indexes `classes_`, so string
  labels come back as strings.
- `score` first runs `lookup_labels` on `y` so an unseen label raises
  instead of silently counting as wrong, then calls `accuracy_score`.

### Tracing one Newton step (the gate's trace step)

On `binary_data` with `alpha = 0`, from the default start (intercept
`logit(ȳ)`, slopes 0), Newton took 6 iterations, with the gap to the optimum roughly
squaring at each step once it was close.
The IRLS test checks the identity behind that: one undamped Newton step
from `θ` equals the weighted least-squares fit of the working response
`z = Aθ + (y − μ)/w` with weights `w = μ(1 − μ)`.

### What the tests show

- **scikit-learn agreement.** Newton matches
  `LogisticRegression(solver="newton-cholesky")` to about `4e-11`
  (`alpha = 0`) and `7e-9` (`alpha = 0.01`); GD with line search to about
  `2e-5` at the default `tol=1e-6`, so the test runs GD with `tol=1e-9`.
- **Iterations.** Newton: 6, 5, 3 for `alpha = 0, 0.01, 1`. GD with line
  search: 345, 190, 32.
- **Separable data.** With `alpha = 0`, `‖coef_‖` keeps growing with
  `max_iter` (100, 1000, 10 000): the MLE does not exist.

### Changes from the design

- **`link(mean(η)) = η` is tested to `1e-10` only for `η ≤ 5`.** For
  large positive `η`, `μ = 1 − e^{−η}` is itself stored with an absolute
  error of about `1e-16`, so `log(1 − μ)` can only be recovered to about
  `eps·e^{η}` (about `1e-3` relative at `η = 30`). That is a float64 limit,
  not a bug in `link`, so above `η = 5` the test checks that
  conditioning-aware bound instead.
- **GD's scikit-learn comparison uses `tol=1e-9`.** At the default
  `tol=1e-6` on the gradient norm, GD stops about `2e-5` from the optimum,
  outside the planned `atol=1e-5`.
- `score` rejects an unseen label explicitly before computing accuracy.
