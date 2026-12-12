# `mlfs/glm/base.py`

Status: Design
Module: 2, GLMs
Derivation: `notes/glm.md` (notes 3.1 the exponential family, 3.2
constructing GLMs, 2.4 Newton's method)

## Purpose

The one piece of Module 2 that knows what a generalised linear model is.
The plan asks for "one exponential-family base class with a link
function": this file holds that class, the negative log-likelihood every
GLM minimises, and the estimator base class that fits it by gradient
descent, stochastic gradient descent or Newton's method.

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
| Hessian | `Σᵢ ∇²a(ηᵢ) ⊗ x̃ᵢx̃ᵢᵀ / n + α·I_slopes` |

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

### Public interface

```python
def check_X(X, n_features=None) -> np.ndarray
def encode_labels(y) -> tuple[np.ndarray, np.ndarray]     # classes (K,), indices (n,)

class ExponentialFamily:                  # abstract; one subclass per model file
    n_outputs: int                        # m: 1 for scalar η, K for the categorical
    def check_y(self, y) -> np.ndarray: ...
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
                 lr=1.0, line_search=True,            # gd and sgd
                 batch_size=32, n_epochs=50, seed=0): ...   # sgd only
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

#### `check_X(X, n_features=None)`

The input check for features, shared by `fit` and the prediction methods.
Labels are checked by the family (`ExponentialFamily.check_y`), because
what counts as a valid `y` depends on the model.

- **Arguments:** `X`, array-like `(n, p)`; `n_features`, if given, the `p`
  the model was fitted with.
- **Returns:** a float copy of `X`.
- **Raises:** `ValueError` if `X` is not 2-D, is empty, contains NaN or
  inf, or has the wrong number of columns.

#### `encode_labels(y)`

Maps arbitrary class labels to indices `0..K−1`, in sorted order, as
scikit-learn's `classes_` does. Shared by the two classifiers, so neither
imports the other.

- **Arguments:** `y`, array-like `(n,)` of hashable, sortable labels
  (ints, strings, bools).
- **Returns:** `(classes, idx)`: the sorted unique labels `(K,)` and
  `(n,)` int indices with `classes[idx] == y`.
- **Raises:** `ValueError` if `y` is not 1-D or is empty.

#### `ExponentialFamily` (class)

An exponential family `p(y; η) = b(y) exp(ηᵀT(y) − a(η))` (notes eq. 3.1),
described by its functions rather than its formula. It is abstract: each
model file defines one subclass (`Bernoulli`, `Categorical`, `Poisson`),
and every method works row by row on `n` examples at once. `eta` and `mu`
are always 2-D, `(n, m)`, even when `m = 1`, so the base code never
special-cases scalar families.

- `n_outputs`: `m`, the length of `η` and of `T(y)`.
- `check_y(y)`: validates targets and returns them as an array the other
  methods accept. Raises `ValueError` for impossible targets (a Bernoulli
  `y` outside `{0, 1}`, a negative count).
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
    `Σᵢ covariance(ηᵢ) ⊗ aᵢaᵢᵀ / |idx| + α·diag(slope mask)`, in the
    row-major order of `θ`. For `m = 1` it is `A[idx]ᵀ W A[idx] / |idx|`
    with `W = diag(covariance)`, the IRLS form;
  - `n_samples = n`.

  `idx=None` means all rows, per the `optim` contract, and every function
  slices by `idx` so that SGD sees real minibatches.
- **Raises:** `ValueError` if `alpha < 0`, or if `A` and `T` disagree in
  length or `T` does not have `family.n_outputs` columns.

#### `GLM` (class)

The estimator base for the three models: a canonical-link GLM fitted by
maximum likelihood (with an optional L2 penalty). A subclass sets
`self.family` and supplies two hooks (below) that translate between the
user's labels and parameter layout and the base's `(n, m)` and `(d, m)`
arrays. It is not meant to be instantiated on its own.

- `__init__(...)`:
  - `solver`: `"newton"` (`optim.Newton`, which on this loss is IRLS),
    `"gd"` (`optim.GradientDescent`) or `"sgd"` (`optim.SGD`, the notes'
    stochastic gradient ascent rule with `batch_size=1`). Anything else
    raises `ValueError`.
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
    and whether to backtrack. Line search is on by default because the
    Poisson loss has no global Lipschitz constant, so no fixed step is
    safe for every problem. For SGD, `lr` is the fixed step and
    `line_search` is ignored.
  - `batch_size`, `n_epochs`, `seed`: passed to `SGD` (no momentum).
- `fit(X, y, theta0=None)`: checks `X`, turns `y` into `T` through the
  subclass hook, builds `A` and `nll_objective`, runs the optimiser from
  `theta0` and stores the fitted attributes below. The default start is
  `Θ = 0` except the intercept row, which is `family.link(mean(T))`: the
  maximum-likelihood fit of the intercept-only model. That start is the
  same for every solver, so iteration counts are comparable. Returns
  `self`. Raises `ValueError` for a bad `theta0` shape, and
  `FloatingPointError` (from `optim`) if a fixed-step run diverges.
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

- `_targets(y, fitting)`: returns `T`, `(n, m)`. With `fitting=True` it may
  learn and store label information (`classes_`); with `fitting=False` it
  uses the stored information (and rejects unseen labels).
- `_store(Theta)`: sets the public `coef_` and `intercept_` from the
  `(d, m)` matrix in the subclass's layout. The default writes
  `coef_ = Θ[1:, 0]` and `intercept_ = Θ[0, 0]` (the scalar families).

Class attribute `_newton_ridge = 0.0` is passed as `optim.Newton(ridge=…)`.
`SoftmaxRegression` overrides it, because its Hessian is singular (see
`design/glm/softmax.md`).

#### Internal helpers

| Helper | What it does |
|---|---|
| `GLM._design(X)` | `check_X`, then `mlfs.linear.base.add_intercept` |
| `GLM._make_optimiser()` | Builds `Newton`, `GradientDescent` or `SGD` from the constructor arguments and the solver defaults |
| `GLM._initial_theta(T, d)` | The default start: zeros, with the intercept row at `family.link(T.mean(0))` |
| `GLM._check_fitted()` | Raises `RuntimeError` if `theta_` is not set |
| `_slope_mask(d, m, fit_intercept)` | `(d, m)` array of ones with row 0 zeroed when there is an intercept |

### Classes and data structures

Fitted attributes of every `GLM`:

| Field | Type | Meaning |
|---|---|---|
| `theta_` | `(d, m)` float | All parameters, intercept row first |
| `coef_` | `(p,)` or `(K, p)` | Slopes, in the subclass's layout (set by `_store`) |
| `intercept_` | float or `(K,)` | Intercept(s); `0.0` without an intercept |
| `n_features_in_` | int | `p`, checked by the prediction methods |
| `loss_history_` | `(k + 1,)` float | `OptimResult.loss_history`: the penalised mean NLL (without `log b`) at the start and after each iteration (epoch for SGD) |
| `n_iter_` | int | Iterations (epochs for SGD) run |
| `converged_` | bool | The optimiser's stopping test; always `False` for SGD |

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
- Divergence is loud: a fixed-step run whose loss becomes non-finite raises
  `FloatingPointError`, never returns NaN coefficients.

### Dependencies

NumPy; `mlfs.core.optim` (`Objective`, `Newton`, `GradientDescent`,
`SGD`); `mlfs.linear.base.add_intercept` (one line of plumbing; it does not
import any Module 1 model). Families use `mlfs.core.numerics` in their own
files. Used by `logistic.py`, `softmax.py`, `poisson.py`; the three models
import only this file and `core`, never each other.

## Tests

`tests/test_glm_base.py` (not `test_base.py`, which is Module 1's: pytest
cannot collect two test files with the same name). It uses a small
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
   `{0, 0.3}`, for `idx=None` and a fixed minibatch. `.hess` matches the
   central-difference Jacobian of `.grad` to `1e-6` relative error.
2. **Agreement with the closed form.** With the Gaussian family and
   `alpha = 0`, `GLM` with each solver fits the same coefficients as
   `numpy.linalg.lstsq` on the shared `reg_data` fixture (Newton and GD to
   `atol=1e-6`; SGD to `atol=5e-2`), and Newton gets there in one
   iteration because the loss is quadratic. With `alpha > 0` it matches
   `sklearn.linear_model.Ridge(alpha=alpha·n)` (Ridge's loss is a sum) to
   `1e-6`, which checks that the intercept is not penalised.
3. **Invariants.**
   - `loss_history_` is non-increasing for Newton and for GD with line
     search.
   - The Hessian from `nll_objective` is symmetric and positive
     semi-definite at random `θ` (smallest eigenvalue `≥ −1e-12`).
   - The default start puts the intercept at the intercept-only MLE:
     after `fit` on data with all slopes zero (`X` independent of `y`,
     `alpha` large), `intercept_` is close to `link(mean(T))`.
4. **Behaviour and errors.** `check_X` raises on 1-D, empty, NaN and
   wrong-width input; `encode_labels` round-trips string and int labels in
   sorted order; an unknown solver, a negative `alpha` and a wrong-shape
   `theta0` raise `ValueError`; prediction before `fit` raises
   `RuntimeError`; `X` and `y` are unchanged after `fit`; two SGD fits with
   the same `seed` agree exactly.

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

*Added after implementation.*

### Changes from the design

*Added after implementation.*
