# `mlfs/glm/base.py`

Status: Walkthrough done
Module: 2, GLMs
Derivation: `notes/glm.md` (notes 3.1 the exponential family, 3.2
constructing GLMs, 2.4 Newton's method)

## Purpose

The one piece of Module 2 that knows what a generalised linear model is.
The plan asks for "one exponential-family base class with a link
function": this file holds that class, the negative log-likelihood every
GLM minimises, and the estimator base class that fits it by gradient
descent or Newton's method (the plan's "gradient descent first, then
Newton").

Notes 3.2 builds a GLM from three choices:

1. `y | x; θ` is in an exponential family with natural parameter `η`:
   `p(y; η) = b(y) exp(ηᵀT(y) − a(η))` (notes 3.1, eq. 3.1);
2. the prediction is `h(x) = E[T(y) | x] = ∇a(η)`;
3. `η = θᵀx` (or `ηₖ = θₖᵀx` when `η` is a vector).

With the **canonical link** (choice 3 with the family's own `η`), the
negative log-likelihood of one example is `a(η) − T(y)ᵀη − log b(y)`, and
everything else follows from the family's log-partition function `a`:

| Quantity | Formula (mean over `n` examples) |
|---|---|
| Loss | `J(Θ) = mean_i [a(ηᵢ) − T(yᵢ)ᵀηᵢ] + (α/2)‖Θ_slopes‖²` |
| Gradient | `X̃ᵀ(M − T)/n + αΘ_slopes`, with `M = ∇a(η)` row by row |
| Hessian | `Σᵢ (x̃ᵢx̃ᵢᵀ) ⊗ ∇²a(ηᵢ) / n + α·I_slopes` |

**Relation to the notes' notation.** The notes *maximise* the summed
log-likelihood `ℓ(θ) = Σᵢ log p(yᵢ | xᵢ; θ)` by gradient ascent,
`θ := θ + α∇ℓ(θ)`. This file *minimises* the mean, `J(θ) = −ℓ(θ)/n`
(plus the penalty), because `mlfs.core.optim` minimises averages. The two
are the same iteration when `lr = α·n`: the notes' `α` is `lr/n`, exactly
as in `design/linear/lms.md`. Newton's step `−H⁻¹∇` is the same in both
conventions, because the `1/n` and the sign cancel.

So a model file only has to describe its family (`a`, `∇a`, `∇²a`, `T`,
`b` and the link), and this file does the rest. That is why the notes'
logistic update in 2.1 looks exactly like the LMS rule: both are
`(y − h(x))x` for a canonical-link GLM.

Newton's method on this loss is IRLS (iteratively reweighted least squares)
and, because the link is canonical, also Fisher scoring (notes 2.4): the
observed and the expected Hessian are the same matrix, `X̃ᵀWX̃/n` with
`W = ∇²a(η)`. The logistic tests check one Newton step against the
weighted least-squares form.

Callers: `logistic.py`, `softmax.py` and `poisson.py`, which subclass
`ExponentialFamily` and `GLM`; the experiment
`experiments/glm_newton_vs_gd.py`; the tests.

Out of scope:

- **Non-canonical links** (for example probit, or log link with a
  Gaussian). With a non-canonical link the gradient picks up an extra factor
  and Newton stops being Fisher scoring. Every model here uses its family's
  canonical link.
- **Dispersion parameters** (the Gaussian's `σ²`, notes 3.1 footnote).
  They do not change `θ` and none of the three models needs one.
- L1 and elastic-net penalties, sample weights, offsets (Poisson
  exposure), sparse inputs.

## Structures

### Notation

| Code | Notes (3.1, 3.2) | Meaning |
|---|---|---|
| `Theta` (`Θ`, `(d, m)`) | `θ` (or `θ₁..θ_k`) | Parameters, intercept row first |
| `A` (`add_intercept(X)`) | rows `x` with `x₀ = 1` | Design matrix |
| `p` | `d` | Number of features |
| `eta` | `η` | Natural parameter, `η = θᵀx` |
| `log_partition` | `a(η)` | Log partition function |
| `sufficient_stat` | `T(y)` | Sufficient statistic |
| `log_base_measure` | `log b(y)` | Base measure |
| `mean` | `g(η) = E[T(y); η]` | Response function, inverse canonical link |
| `loss_history_` | `−ℓ(θ)/n` (+ penalty) | Averaged negative log-likelihood |
| `lr` (GD) | `α · n` | The notes' gradient-ascent step on the sum is `α = lr / n` |
| `alpha` | `λ` (9.1) | L2 penalty on the averaged loss, never the notes' `α` |

### Public interface

```python
# Input checks come from mlfs.core.validation (check_X, add_intercept,
# encode_labels); this file defines none of its own.

class ExponentialFamily:                  # abstract; one subclass per model file
    n_outputs: int                        # m: 1 for scalar η, K for the categorical
    def sufficient_stat(self, y) -> np.ndarray: ...       # (n, m)
    def log_partition(self, eta) -> np.ndarray: ...       # (n,)
    def mean(self, eta) -> np.ndarray: ...                # (n, m)   ∇a(η), inverse link
    def covariance(self, eta) -> np.ndarray: ...          # (n, m, m) ∇²a(η)
    def link(self, mu) -> np.ndarray: ...                 # (n, m)   canonical link
    def log_base_measure(self, y) -> np.ndarray: ...      # (n,)     log b(y)

def nll_objective(family, A, T, alpha=0.0, fit_intercept=True) -> Objective

class GLM:                                # abstract; base of the three models
    family: ExponentialFamily
    def __init__(self, solver="newton", alpha=0.0, fit_intercept=True,
                 max_iter=None, tol=None,
                 lr=1.0, line_search=True): ...       # lr, line_search: gd only
    def fit(self, X, y, theta0=None) -> "GLM": ...
    def decision_function(self, X) -> np.ndarray: ...    # η
    def predict_mean(self, X) -> np.ndarray: ...          # E[T(y) | x]
    def log_likelihood(self, X, y) -> float: ...
```

`A` is always the design matrix as the optimiser sees it: `X` with a
leading column of ones when there is an intercept (the notes' `x₀ = 1`).
Parameters are a matrix `Θ` of shape `(d, m)`, `d = p + 1` with an
intercept (row 0 is the intercept), else `d = p`. The optimisers in
`mlfs.core.optim` work on vectors, so `Θ` is passed to them flattened
row-major, `θ = Θ.ravel()`, and reshaped back inside the objective.

### Class and function reference

#### Input checks (from `mlfs.core.validation`)

`fit` and the prediction methods check features with
`core.validation.check_X(X, n_features)` (2-D, non-empty, finite, right
width) and build `A` with `core.validation.add_intercept`. The two
classifiers encode labels with `core.validation.encode_labels`. These were
first designed into this file; they moved to `core` (12 Dec 2026) so that
`glm` does not import `linear` and later modules do not import `glm`. See
[design/core/validation.md](../core/validation.md). Targets are checked
once, by each model's `_targets` hook, because what counts as a valid `y`
depends on the model.

#### `ExponentialFamily` (class)

An exponential family `p(y; η) = b(y) exp(ηᵀT(y) − a(η))` (notes eq. 3.1),
described by its functions rather than its formula. It is abstract: each
model file defines one subclass (`Bernoulli`, `Categorical`, `Poisson`),
and every method works row by row on `n` examples at once. `eta` and `mu`
are always 2-D, `(n, m)`, even when `m = 1`, so the base code never
special-cases scalar families.

- `n_outputs`: `m`, the length of `η` and of `T(y)`.
- `sufficient_stat(y)`: `T(y)`, shape `(n, m)`. `y` itself for the
  Bernoulli and Poisson, the one-hot vector for the categorical.
- `log_partition(eta)`: `a(η)`, shape `(n,)`. It must be computed stably
  (log-sum-exp style), because the loss is built from it.
- `mean(eta)`: `∇a(η) = E[T(y)]`, shape `(n, m)`. This is the response
  function, the inverse of the canonical link: the sigmoid, the softmax, or
  `exp`.
- `covariance(eta)`: `∇²a(η) = Cov[T(y)]`, shape `(n, m, m)`: the IRLS
  weights. Positive semi-definite, which is why the loss is convex.
- `link(mu)`: the canonical link `g(μ) = η`, the inverse of `mean`. `GLM`
  uses it once, to start the intercept at the intercept-only fit
  (`link(mean(T))`); the tests check `link(mean(η)) = η`.
- `log_base_measure(y)`: `log b(y)`, shape `(n,)`. Constant in `θ`, so the
  loss leaves it out; `GLM.log_likelihood` adds it back so that the value
  is a true log-likelihood.

#### `nll_objective(family, A, T, alpha=0.0, fit_intercept=True)`

Builds the penalised mean negative log-likelihood of the table above as an
`mlfs.core.optim.Objective`, so any optimiser in `optim` can minimise it.
It is public so the tests can run the gradient check, and compare the
Hessian with a numerical one, on exactly the function the models minimise.

- **Arguments:**
  - `family`: an `ExponentialFamily`.
  - `A`: `(n, d)` design matrix (with the ones column if `fit_intercept`).
  - `T`: `(n, m)` sufficient statistics, `family.sufficient_stat(y)`.
  - `alpha`: L2 penalty strength, `≥ 0`, on every row of `Θ` except the
    intercept row. The loss is a mean, so `alpha` does not need to grow
    with `n`.
  - `fit_intercept`: whether row 0 of `Θ` is the intercept (and so is not
    penalised).
- **Returns:** an `Objective` over flat `θ` of length `d·m`, with
  - `loss(θ, idx)`: `mean_{i∈idx}[a(ηᵢ) − T(yᵢ)ᵀηᵢ] + (α/2)‖Θ_slopes‖²`
    with `η = A[idx]Θ`;
  - `grad(θ, idx)`: `(A[idx]ᵀ(M − T[idx])/|idx| + αΘ_slopes).ravel()`;
  - `hess(θ, idx)`: the `(d·m, d·m)` matrix
    `Σᵢ (aᵢaᵢᵀ) ⊗ covariance(ηᵢ) / |idx| + α·diag(slope mask)`, in the
    row-major order of `θ`. Each feature occupies a contiguous block of
    `m` outputs, so example `i` contributes `aᵢⱼ aᵢₖ covariance(ηᵢ)` to
    feature block `(j, k)` before averaging. For `m = 1` it is `A[idx]ᵀ W A[idx] / |idx|`
    with `W = diag(covariance)`, the IRLS form;
  - `n_samples = n`.

  `idx=None` means all rows, per the `optim` contract. The functions
  slice by `idx` so the objective honours that contract, although no GLM
  solver passes minibatches (there is no SGD solver; see `GLM`).
- **Raises:** `ValueError` if `alpha < 0`, or if `A` and `T` disagree in
  length or `T` does not have `family.n_outputs` columns.

#### `GLM` (class)

The estimator base for the three models: a canonical-link GLM fitted by
maximum likelihood (with an optional L2 penalty). A subclass supplies
three hooks (below): one that builds its family, and two that translate
between the user's labels and parameter layout and the base's `(n, m)`
and `(d, m)` arrays. It is not meant to be instantiated on its own.

- `__init__(...)`:
  - `solver`: `"newton"` (`optim.Newton`, which on this loss is IRLS) or
    `"gd"` (`optim.GradientDescent`). Anything else raises `ValueError`.
    There is deliberately no SGD solver: the plan compares GD with Newton,
    and the notes' stochastic rule for logistic regression is the LMS rule
    Module 1 already built on `optim.SGD`.
  - `alpha`: L2 penalty, as in `nll_objective`.
  - `fit_intercept`: prepend the ones column, and leave its row
    unpenalised.
  - `max_iter`: Newton or GD iterations. `None` means 50 for Newton and
    10 000 for GD.
  - `tol`: the stopping tolerance. `None` means `1e-8` on the Newton
    decrement for Newton and `1e-6` on the gradient norm for GD. These are
    looser than `optim`'s own defaults because a log-likelihood of order 1
    cannot resolve a decrement below about `1e-8` in float64 (the
    prototype stopped with `converged=False` at `optim.Newton`'s `1e-10`).
  - `lr`, `line_search`: GD's step (the first trial step with line search)
    and whether to backtrack; ignored by Newton. Line search is on by
    default because the Poisson loss has no global Lipschitz constant, so
    no fixed step is safe for every problem. Backtracking only ever
    *shrinks* the step, so `lr` is also a cap: if it is below `1/L`, GD
    with line search is slower than a fixed `1/L` step. The prototype hit
    exactly this (logistic regression, unit-scale features, `1/L ≈ 3.4`:
    `lr = 1` took 4 times as many iterations as the fixed step, while
    `lr = 10/L` took fewer). Pass a larger `lr` when the scale is known;
    the experiment does.
- `fit(X, y, theta0=None)`: checks `X`, validates and encodes `y` through
  `_targets`, sets `self.family = _make_family()`, forms
  `T = family.sufficient_stat(encoded y)`, builds `A` and `nll_objective`, runs the optimiser from
  `theta0` and stores the fitted attributes below. The default start is
  `Θ = 0` except the intercept row, which is `family.link(mean(T))`: the
  maximum-likelihood fit of the intercept-only model. That start is the
  same for every solver, so iteration counts are comparable. At this
  start the gradient's intercept row is exactly zero (`mean(μ − T) = 0`),
  which the tests use. Returns `self`. Raises `ValueError` for a bad
  `theta0` shape, or for `solver="newton"` when `d·m` exceeds
  `_max_newton_size` (below); `FloatingPointError` (from `optim`) if a
  fixed-step run diverges.
- `decision_function(X)`: `η = AΘ`, the linear predictor: `(n,)` for
  `m = 1`, `(n, K)` for the categorical. Raises `RuntimeError` before
  `fit`.
- `predict_mean(X)`: `family.mean(η)`, the model's `E[T(y) | x]`, with the
  same shape as `decision_function`. The subclasses' `predict_proba` and
  `predict` are built from it.
- `log_likelihood(X, y)`: the mean log-likelihood
  `mean_i [log b(yᵢ) + T(yᵢ)ᵀηᵢ − a(ηᵢ)]`, without the penalty. Used by the
  tests and the experiment; the maximised value at the fit is
  `−loss_history_[-1] + mean log b(y)` when `alpha = 0`.

Subclass hooks (single underscore: part of the subclass contract, not of
the user interface):

- `_targets(y, fitting)`: the one place targets are validated. Returns
  the encoded targets `(n,)` that `family.sufficient_stat` and
  `family.log_base_measure` accept (0/1, class indices, or counts), and
  raises `ValueError` for impossible targets. With
  `fitting=True` it may learn and store label information (`classes_`);
  with `fitting=False` it uses the stored information (and rejects unseen
  labels).
- `_make_family()`: returns the `ExponentialFamily` to fit. `fit` calls it
  after `_targets(y, fitting=True)`, so a family that depends on the
  labels (the categorical needs `K`) can be built from `classes_`; the
  result is stored as `self.family`.
- `_store(Theta)`: sets the public `coef_` and `intercept_` from the
  `(d, m)` matrix in the subclass's layout. The default, for the scalar
  families, writes `coef_ = Θ[1:, 0]` and `intercept_ = Θ[0, 0]` with an
  intercept, and `coef_ = Θ[:, 0]`, `intercept_ = 0.0` without one. Every
  override must make the same split on `fit_intercept`.

Class attributes a subclass may override:

- `_newton_ridge = 0.0`: passed as `optim.Newton(ridge=…)`.
  `SoftmaxRegression` overrides it, because its Hessian is singular (see
  `design/glm/softmax.md`).
- `_max_newton_size = 2000`: the largest `d·m` for which `solver="newton"`
  is allowed. The Hessian is `(d·m)²` floats and costs `O(n·d²·m²)` to
  build: 32 MB at the cap, but softmax on MNIST (`d = 785`, `K = 10`)
  would be a `7850 × 7850` matrix, about 0.5 GB, rebuilt every iteration.
  Above the cap `fit` raises `ValueError` and says to use
  `solver="gd"`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `GLM._design(X)` | `core.validation.check_X`, then `core.validation.add_intercept` |
| `GLM._make_optimiser(size)` | Checks `size = d·m` against `_max_newton_size` for Newton, then builds `Newton` or `GradientDescent` from the constructor arguments and the solver defaults |
| `GLM._initial_theta(T, d)` | The default start: zeros, with the intercept row at `family.link(T.mean(0))` when there is an intercept |
| `GLM._check_fitted()` | Raises `RuntimeError` if `theta_` is not set |
| `_slope_mask(d, m, fit_intercept)` | `(d, m)` array of ones with row 0 zeroed when there is an intercept |
| `GLM._eta(X)` | Checks fitted and `X`'s width, returns `η = AΘ` as `(n, m)` |
| `_lookup_labels(classes, y)` | Indices of `y` in the sorted `classes`; `ValueError` on a label not seen in `fit`. Used by both classifiers' `_targets(fitting=False)` |

### Classes and data structures

Fitted attributes of every `GLM`:

| Field | Type | Meaning |
|---|---|---|
| `theta_` | `(d, m)` float | All parameters, intercept row first |
| `coef_` | `(p,)` or `(K, p)` | Slopes, in the subclass's layout (set by `_store`) |
| `intercept_` | float or `(K,)` | Intercept(s); `0.0` without an intercept |
| `n_features_in_` | int | `p`, checked by the prediction methods |
| `family` | `ExponentialFamily` | From `_make_family()` |
| `loss_history_` | `(k + 1,)` float | `OptimResult.loss_history`: the penalised mean NLL (without `log b`) at the start and after each iteration |
| `n_iter_` | int | Iterations run |
| `converged_` | bool | The optimiser's stopping test |

### Contracts

- Losses are means over examples, as everywhere in `optim`, and the
  penalty is `(α/2)‖·‖²` on that mean. The scikit-learn mapping is in each
  model's doc.
- Arrays passed to `ExponentialFamily` methods are 2-D `(n, m)`; nothing
  is squeezed until `_store` and the public prediction methods.
- Inputs are never modified; `fit` works on copies.
- With `solver="newton"` or `line_search=True`, `loss_history_` is
  non-increasing (Armijo backtracking accepts only strict decreases). This
  is the plan's "log-likelihood never decreases".
- Newton is for small problems: `d·m ≤ _max_newton_size`, checked
  before any Hessian is built.
- Divergence is loud: a fixed-step run whose loss becomes non-finite raises
  `FloatingPointError`, never returns NaN coefficients.

### Dependencies

NumPy; `mlfs.core.optim` (`Objective`, `Newton`, `GradientDescent`); `mlfs.core.validation` (`check_X`, `add_intercept`, `encode_labels`).
It imports nothing from `mlfs.linear`. Families use `mlfs.core.numerics` in their own
files. Used by `logistic.py`, `softmax.py`, `poisson.py`; the three models
import only this file and `core`, never each other.

## Tests

`tests/test_glm_base.py` (`base.py` also exists in `linear`, so the
package goes in the name; see the test file naming rule in
[design/README.md](../README.md)). It uses a small
**Gaussian family defined inside the test file** (`a(η) = η²/2`,
`T(y) = y`, `b(y) = exp(−y²/2)/√(2π)`),
because notes 3.2.1 says OLS is a GLM: that gives an exact answer to
compare with, without adding a fourth model to the package.

1. **Gradient and Hessian check.** For the Gaussian test family and for a
   second test family with `m = 2` (a correlated Gaussian,
   `a(η) = ½ηᵀSη` for a fixed positive definite `S`, so the covariance has
   off-diagonal entries and the Kronecker ordering of the Hessian is really
   exercised), `nll_objective(...).grad` passes
   `check_grad` against `.loss` at a random `θ` with `alpha` in
   `{0, 0.3}` and `fit_intercept` in `{True, False}` (without an
   intercept every row is penalised), for `idx=None` and a fixed
   minibatch. `.hess` matches the
   central-difference Jacobian of `.grad` to `1e-6` relative error.
2. **Agreement with the closed form.** With the Gaussian family and
   `alpha = 0`, `GLM` with both solvers fits the same coefficients as
   `numpy.linalg.lstsq` on the shared `reg_data` fixture (Newton and GD to
   `atol=1e-6`), with and without an intercept, and Newton gets there in
   one iteration because the loss is quadratic. Without an intercept,
   `intercept_` is exactly `0.0` and `coef_` has length `p` (the `_store`
   split). With `alpha > 0` it matches
   `sklearn.linear_model.Ridge(alpha=alpha·n)` (Ridge's loss is a sum) to
   `1e-6`, which checks that the intercept is not penalised.
3. **Invariants.**
   - `loss_history_` is non-increasing for Newton and for GD with line
     search.
   - The Hessian from `nll_objective` is symmetric and positive
     semi-definite at random `θ` (smallest eigenvalue `≥ −1e-12`).
   - The default start puts the intercept at the intercept-only MLE,
     checked exactly: at `_initial_theta(T, d)` the intercept row of
     `nll_objective(...).grad` is zero to `1e-12`, for both test
     families. Each model's test file repeats this for its own family.
4. **Behaviour and errors.** (`check_X` and `encode_labels` are tested in
   `tests/test_validation.py`.) `fit` and `predict_mean` raise
   `ValueError` on NaN and wrong-width input; an unknown solver, a negative `alpha` and a wrong-shape
   `theta0` raise `ValueError`; prediction before `fit` raises
   `RuntimeError`; `X` and `y` are unchanged after `fit`; Newton on a
   problem with `d·m` above `_max_newton_size` (lowered on a test
   subclass, so the test stays small) raises `ValueError` before building
   a Hessian, and GD on the same problem runs.

Shared classification fixtures for the model tests go in
`tests/conftest.py`, next to Module 1's regression ones:

- `binary_data`: `n = 500`, `p = 5`, standard normal `X`, labels drawn
  from `Bernoulli(sigmoid(Xw + 0.5))`, so the classes overlap and the
  unpenalised MLE exists;
- `multi_data`: the same `X`, `K = 4` classes drawn from
  `softmax(XW)`;
- `count_data`: `X` scaled by 0.3, counts drawn from
  `Poisson(exp(Xw + 1))`.

## Code walkthrough

### `nll_objective`

```python
mask = _slope_mask(d, m, fit_intercept)          # (d, m), row 0 zero with an intercept

def rows(idx):
    return (A, T) if idx is None else (A[idx], T[idx])

loss = mean(a(η) − Σₖ Tₖηₖ) + (α/2)·Σ mask·Θ²      # η = A[idx] Θ
grad = (A[idx]ᵀ (mean(η) − T[idx]) / |idx| + α·mask·Θ).ravel()
hess = einsum("ij,il,ikq->jklq", A, A, C).reshape(dm, dm) / |idx| + α·diag(mask)
```

Each closure first reshapes the flat `θ` back to `Θ` (`(d, m)`, row-major),
so the rest of the code works with matrices and only the optimiser sees a
vector. `rows` applies the `optim` minibatch contract in one place, as in
Module 1's `squared_loss_objective`.

The loss and gradient need only two family calls, `log_partition` and
`mean`, which is the whole point of the canonical link: `M − T` is the
notes' `h(x) − y` for every family.

**The Hessian's ordering.** Entry `θ[j·m + k]` is `Θ[j, k]` (feature `j`,
output `k`). So the Hessian entry for `(j, k)` and `(l, q)` is
`Σᵢ A[i,j]·A[i,l]·Cᵢ[k,q] / n`, which the `einsum` computes directly. In
Kronecker notation, for this row-major order it is `Σᵢ (aᵢaᵢᵀ) ⊗ Cᵢ`
(feature block outside, output block inside); the table in Purpose writes
the factors the other way round, which is the same matrix in column-major
order. The `m = 2` correlated-Gaussian test family, whose `C` has
off-diagonal entries, is what checks that the order is right. For `m = 1`
the code takes the IRLS shortcut `(Aᵀ * w) @ A` with `w = C[:, 0, 0]`, which
avoids the 4-index intermediate.

The penalty adds `α` to the diagonal only where `mask` is 1, so the
intercept row is never penalised.

### `GLM.fit`

1. `_design(X)`: `check_X`, then `add_intercept`.
2. `_targets(y, fitting=True)`: the subclass validates and encodes `y` (and
   learns `classes_`); `fit` then checks that `y` and `X` have the same
   number of rows.
3. `family = _make_family()`, `m = family.n_outputs`.
4. `_make_optimiser(d·m)`: refuses Newton above `_max_newton_size`
   **before** `T`, the objective or any Hessian exists. Newton gets
   `max_iter=50`, `tol=1e-8`, `ridge=_newton_ridge`; GD gets `lr`,
   `max_iter=10 000`, `tol=1e-6`, `line_search`.
5. `T = family.sufficient_stat(y)`, `objective = nll_objective(...)`.
6. The start: `theta0` (`(d, m)`, or `(d,)` for a scalar family), or
   `_initial_theta`, which is zeros with the intercept row set to
   `family.link(T.mean(0))`. At that point `mean(η) = mean(T)` on every row,
   so the intercept row of the gradient, `Σᵢ (μ − Tᵢ)/n`, is exactly zero.
7. `optimiser.minimize(objective, Θ₀.ravel())`, then store `theta_`
   (reshaped), `n_features_in_`, `loss_history_`, `n_iter_`,
   `converged_`, and call `_store` for `coef_` and `intercept_`.

**`converged_` for Newton.** `optim.Newton` returns before `max_iter`
without converging only when Armijo backtracking cannot find any step that
lowers the loss: the decrease it is looking for is below float64
round-off. Newton's direction is always a descent direction (the Hessian
is made positive definite), and the loss is convex, so that means the fit
is at the optimum to machine precision. `fit` reports that as converged.
Without this, Poisson regression with `alpha = 1` started from all zeros
ended with a Newton decrement of `1.7e-8`, just above the `1e-8`
tolerance: the loss (about −2.2) cannot resolve a decrease of
`decrement²/2 ≈ 1.5e-16`, so the run stopped with `converged=False`
although the coefficients matched scikit-learn to `1e-16`. GD's flag is
left as `optim` reports it.

### Prediction

`_eta(X)` checks that the model is fitted (`theta_` exists), checks `X`
against `n_features_in_`, and returns `A Θ`, always `(n, m)`.
`decision_function` and `predict_mean` squeeze the column when `m = 1`.
`log_likelihood` encodes `y` with `_targets(y, fitting=False)` (so an unseen
class label raises), then averages `log b(y) + Tᵀη − a(η)`.

### `_lookup_labels(classes, y)`

`np.searchsorted` on the sorted `classes_`, clipped into range, then
compared with `y`: any mismatch is a label not seen in `fit` and raises
`ValueError`. Both classifiers use it for prediction-time targets.

### What the tests show

- With the Gaussian test family the loss is exactly OLS, so Newton lands
  on the `lstsq` solution in one step, and with `alpha > 0` the fit equals
  scikit-learn's `Ridge(alpha·n)` with an unpenalised intercept.
- The Hessian matches the numerical Jacobian of the gradient to `1e-6`
  for both test families, with and without an intercept, for all rows and
  for a minibatch.

### Changes from the design

- **`converged_` for Newton** (above): a Newton run that stops before
  `max_iter` because no step can lower the loss in float64 counts as
  converged. The design did not cover this case; the `1e-8` default was
  chosen to avoid it but sits right at the edge for an order-1 loss.
- **New internal helper `_lookup_labels(classes, y)`** in `base.py`: both
  classifiers need the same "encode with the classes seen in `fit`" step,
  and the models must not import each other, so it lives in the base.
- **New internal helper `GLM._eta(X)`**, shared by `decision_function`,
  `predict_mean` and `log_likelihood`.
- `alpha < 0` and an unknown `solver` raise in `__init__` (and `alpha < 0`
  again in `nll_objective`), rather than waiting for `fit`.
- `theta0` may also be `(d,)` for a scalar family, as well as `(d, 1)`.
- `fit` also raises `ValueError` when `X` and `y` have different lengths
  (the design left this implicit).
- The Newton cap test patches `optim.Newton.minimize` to prove the refusal
  happens before any optimisation, rather than lowering the cap alone.
