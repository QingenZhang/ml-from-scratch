# `mlfs/mixture/gmm.py`

Status: Walkthrough done
Module: 8, clustering and EM
Derivation: `notes/mixture.md` (notes 11.1 EM for a mixture of
Gaussians; 11.3 general EM and the ELBO; 11.4 the mixture of Gaussians
revisited)

## Purpose

The notes' mixture of Gaussians fitted by EM (11.1, 11.4). The model:

```
z⁽ⁱ⁾ ~ Multinomial(φ),        x⁽ⁱ⁾ | z⁽ⁱ⁾ = j ~ N(μ_j, Σ_j),        j = 1..k
```

with `z⁽ⁱ⁾` latent. Maximum likelihood on
`ℓ(φ, μ, Σ) = Σᵢ log Σⱼ p(x⁽ⁱ⁾ | z⁽ⁱ⁾ = j; μ, Σ) φ_j` has no closed form,
so EM alternates:

- **E-step:** `w_j⁽ⁱ⁾ := p(z⁽ⁱ⁾ = j | x⁽ⁱ⁾; φ, μ, Σ)`, by Bayes' rule.
- **M-step:** `φ_j := (1/n) Σᵢ w_j⁽ⁱ⁾`,
  `μ_j := Σᵢ w_j⁽ⁱ⁾ x⁽ⁱ⁾ / Σᵢ w_j⁽ⁱ⁾`,
  `Σ_j := Σᵢ w_j⁽ⁱ⁾ (x⁽ⁱ⁾ − μ_j)(x⁽ⁱ⁾ − μ_j)ᵀ / Σᵢ w_j⁽ⁱ⁾`.

These are GDA's estimates (notes 4.1) with the indicator `1{z⁽ⁱ⁾ = j}`
replaced by the soft guess `w_j⁽ⁱ⁾`, and k-means with soft assignments.

Notes 11.3 shows why it works: for any distributions `Qᵢ` over `z⁽ⁱ⁾`,
Jensen's inequality gives `ℓ(θ) ≥ ELBO(Q, θ)`, with equality when `Qᵢ` is
the posterior (11.10). The E-step makes the bound tight, the M-step
maximises it in `θ`, so `ℓ(θ⁽ᵗ⁺¹⁾) ≥ ELBO(Q, θ⁽ᵗ⁺¹⁾) ≥ ELBO(Q, θ⁽ᵗ⁾) = ℓ(θ⁽ᵗ⁾)`
(11.13): **the log-likelihood never decreases**, the invariant the build
plan asks the tests to check. The file exposes the ELBO so the tests can
check each link of that chain.

Three numerical choices the build plan asks for:

- **Full covariances.** Each `Σ_j` is a full `p × p` matrix, as in the
  notes. Densities use its Cholesky factor `L_j` (`core.numerics`):
  `log N(x; μ, Σ) = −½‖L⁻¹(x − μ)‖² − Σ log diag L − (p/2) log 2π`, so no
  inverse or determinant is formed.
- **Log-sum-exp responsibilities.** The E-step works with
  `log ρ_ij = log φ_j + log N(x⁽ⁱ⁾; μ_j, Σ_j)`, which can be −1000 for every
  `j` far from the data; `exp` would underflow to `0/0`. So
  `log p(x⁽ⁱ⁾) = logsumexp_j log ρ_ij` and
  `log w_j⁽ⁱ⁾ = log ρ_ij − log p(x⁽ⁱ⁾)` (`core.numerics.logsumexp`).
- **A covariance floor.** A component that collapses onto one point (or a
  line in 2-d) has a singular `Σ_j` and an unbounded likelihood. After
  each M-step `reg_covar · I` is added to every `Σ_j` (scikit-learn's
  `reg_covar`, default `1e-6`). It makes the M-step a slightly
  regularised maximiser, so the monotonicity holds exactly only for
  `reg_covar = 0`; with the default the tests allow a `1e-9` relative
  slack. Each `Σᵢ w_j⁽ⁱ⁾` also gets `10·ε` (machine epsilon) added, as in
  scikit-learn, so an empty component does not divide by zero.

**Initialisation.** EM needs a starting `θ⁽⁰⁾`. With `init="k-means++"`
(default) or `"random"`, the means come from `mixture.base.init_centroids`
(shared with k-means), every point is assigned to its nearest mean (hard
`w`), and one M-step gives `φ⁽⁰⁾`, `μ⁽⁰⁾`, `Σ⁽⁰⁾`. With a tuple
`(weights, means, covariances)` EM starts from exactly those, which is how
the tests start scikit-learn from the same point. scikit-learn's default
start runs k-means to convergence; here that would mean importing
`kmeans.py` from `gmm.py`, which model files do not do. (scikit-learn's own
`"k-means++"` start is different again: only the `k` seed points get
responsibility 1, so its first covariances are `reg_covar · I`.)

`n_init` restarts keep the run with the highest final log-likelihood,
since EM, like k-means, finds local optima (11.1).

Callers: the tests, the Module 8 EM experiment, users.

Out of scope: tied, diagonal and spherical covariances, variational
(Bayesian) mixtures, BIC and AIC, sampling, and a k-means start.

## Structures

### Notation

| Code | Notes (ch. 11) | Meaning |
|---|---|---|
| `n_components` | `k` | Number of Gaussians |
| `p` (features) | `d` | |
| `weights_` | `φ₁..φ_k` | Mixing proportions, `(k,)`, sum to 1 |
| `means_` | `μ₁..μ_k` | `(k, p)` |
| `covariances_` | `Σ₁..Σ_k` | `(k, p, p)`, each symmetric positive definite |
| `resp`, `predict_proba(X)` | `w_j⁽ⁱ⁾ = Qᵢ(z⁽ⁱ⁾ = j)` | Responsibilities, `(n, k)`, rows sum to 1 |
| `log_gaussian(X, μ, Σ)` | `log p(x⁽ⁱ⁾ \| z⁽ⁱ⁾ = j; μ, Σ)` | `(n, k)` |
| `score_samples(X)` | `log p(x⁽ⁱ⁾; φ, μ, Σ)` | `(n,)` |
| `score(X)`, `log_likelihood_history_` | `ℓ(φ, μ, Σ) / n` | Averaged, like scikit-learn's `score` and `lower_bound_` |
| `elbo(X, resp, ...)` | `ELBO(Q, θ) / n` (11.11, Remark after 11.13) | `≤ ℓ/n`, equal at the posterior |
| `reg_covar` | none (not in the notes) | Covariance floor `+ reg_covar·I` |
| `predict(X)` | `argmax_j w_j⁽ⁱ⁾` | Hard assignment, `0..k−1` |

### Public interface

```python
@dataclass(frozen=True)
class EMResult:
    weights: np.ndarray            # (k,)
    means: np.ndarray              # (k, p)
    covariances: np.ndarray        # (k, p, p)
    resp: np.ndarray               # (n, k), the posterior at the final θ
    log_likelihood: float          # ℓ/n at the final θ
    history: np.ndarray            # (n_iter + 1,), ℓ/n at θ⁽⁰⁾ … θ⁽ⁿ_ⁱᵗᵉʳ⁾
    weights_path: np.ndarray       # (n_iter + 1, k)
    means_path: np.ndarray         # (n_iter + 1, k, p)
    covariances_path: np.ndarray   # (n_iter + 1, k, p, p)
    n_iter: int
    converged: bool

def log_gaussian(X, means, covariances) -> np.ndarray                   # (n, k)
def e_step(X, weights, means, covariances) -> tuple[np.ndarray, float]  # log resp (n, k), ℓ/n
def m_step(X, resp, reg_covar=1e-6) -> tuple[np.ndarray, np.ndarray, np.ndarray]
def elbo(X, resp, weights, means, covariances) -> float
def init_params(X, n_components, init="k-means++", rng=None, reg_covar=1e-6) -> tuple
def em(X, weights, means, covariances, max_iter=100, tol=1e-3, reg_covar=1e-6) -> EMResult

class GaussianMixture:
    def __init__(self, n_components=1, init="k-means++", n_init=1, max_iter=100,
                 tol=1e-3, reg_covar=1e-6, seed=None): ...
    def fit(self, X) -> "GaussianMixture": ...
    def predict_proba(self, X) -> np.ndarray: ...   # (m, k)
    def predict(self, X) -> np.ndarray: ...         # (m,)
    def fit_predict(self, X) -> np.ndarray: ...     # (n,)
    def score_samples(self, X) -> np.ndarray: ...   # (m,)
    def score(self, X) -> float: ...                # mean log-likelihood
```

### Class and function reference

#### `log_gaussian(X, means, covariances)`

The log-density of every row under every component,
`log N(x⁽ⁱ⁾; μ_j, Σ_j)`, via each `Σ_j`'s Cholesky factor.

- **Arguments:** `X` `(n, p)`, `means` `(k, p)`, `covariances` `(k, p, p)`.
- **Returns:** `(n, k)` float.
- **Raises:** `ValueError` if some `Σ_j` is not positive definite (the
  message suggests a larger `reg_covar`).

#### `e_step(X, weights, means, covariances)`

The E-step in log space.

- **Returns:** `log_resp` `(n, k)` (each row's `exp` sums to 1) and the
  average log-likelihood `ℓ/n` at the given parameters (a by-product of
  the normaliser, so the loop gets `ℓ` for free).

#### `m_step(X, resp, reg_covar=1e-6)`

The M-step: the notes' three updates from responsibilities `resp`
`(n, k)` (any non-negative rows summing to 1, hard or soft), then the
floor.

- **Returns:** `weights` `(k,)`, `means` `(k, p)`, `covariances`
  `(k, p, p)` with `reg_covar·I` added.

#### `elbo(X, resp, weights, means, covariances)`

`(1/n) Σᵢ Σⱼ w_j⁽ⁱ⁾ log(p(x⁽ⁱ⁾, z⁽ⁱ⁾ = j; θ) / w_j⁽ⁱ⁾)`, the notes'
evidence lower bound for the distributions `Qᵢ = resp[i]` (terms with
`w = 0` contribute 0).

- **Returns:** a float `≤ ℓ(θ)/n`, equal when `resp` is the E-step's
  posterior at `θ`.

#### `init_params(X, n_components, init="k-means++", rng=None, reg_covar=1e-6)`

The starting `θ⁽⁰⁾ = (φ, μ, Σ)` for EM.

- **Arguments:** `X` `(n, p)`; `init` `"k-means++"` or `"random"` (means
  from `mixture.base.init_centroids`, every point hard-assigned to its
  nearest mean, then one `m_step`) or a tuple `(weights, means,
  covariances)` (validated and copied); `rng` a `Generator`, an int or
  `None`.
- **Returns:** `weights` `(k,)`, `means` `(k, p)`, `covariances`
  `(k, p, p)`.
- **Raises:** `ValueError` for `n_components` outside `1..n`, an unknown
  name, or a tuple with wrong shapes, weights that are not a distribution
  or a covariance that is not positive definite.

#### `EMResult` (dataclass)

One run of EM from one start: what `em` returns and what
`GaussianMixture` keeps from its best run. Fields as in the interface.

#### `em(X, weights, means, covariances, max_iter=100, tol=1e-3, reg_covar=1e-6)`

EM from the given `θ⁽⁰⁾` (not modified): E-step, then repeat M-step and
E-step.

- **Arguments:** `X` `(n, p)` float (already checked); the starting
  parameters; `max_iter` the most M-steps; `tol ≥ 0` the stopping
  threshold on the change in `ℓ/n` (scikit-learn's meaning; `tol = 0`
  runs all `max_iter` steps); `reg_covar ≥ 0`.
- **Returns:** an `EMResult`. `history[t]` is `ℓ/n` after `t` M-steps;
  `resp` is the posterior at the final parameters. `converged` is `True`
  if `|history[t] − history[t−1]| < tol` before `max_iter`.

#### `GaussianMixture` (class)

A mixture of `k` full-covariance Gaussians fitted by EM. Use it for soft
clustering, or as a density model of `x`.

- `__init__(n_components=1, init="k-means++", n_init=1, max_iter=100,
  tol=1e-3, reg_covar=1e-6, seed=None)`: `init` is `"k-means++"`,
  `"random"` (means from `mixture.base`, then a hard M-step) or a tuple
  `(weights, means, covariances)` (then `n_init` is ignored). Raises
  `ValueError` for `n_components < 1`, `n_init < 1`, `max_iter < 1`,
  negative `tol` or `reg_covar`, or an unknown `init` name.
- `fit(X)`: checks `X`, runs `em` from `n_init` starts and keeps the
  highest final `ℓ` (the first on a tie). Stores `weights_`, `means_`,
  `covariances_`, `log_likelihood_history_`, `lower_bound_` (the last
  history entry), `n_iter_`, `converged_`, `run_log_likelihoods_`
  `(n_init,)` and `n_features_in_`. Raises `ValueError` if
  `n_components > n`, or if an `init` tuple has the wrong shapes, weights
  that are not a distribution, or a covariance that is not positive
  definite. Returns `self`.
- `predict_proba(X)`: responsibilities `(m, k)`.
- `predict(X)`: `argmax` of `predict_proba`, `(m,)`.
- `fit_predict(X)`: `fit(X).predict(X)`.
- `score_samples(X)`: `log p(x; θ)` per row, `(m,)`.
- `score(X)`: mean of `score_samples(X)`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_check_params(weights, means, covariances, k, p)` | Shape, distribution and positive-definiteness checks for a tuple `init` (used by `init_params`); returns float copies |
| `GaussianMixture._check_fitted()` | `RuntimeError` before `fit` |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `weights_` | `(k,)` float | `φ`, positive, sums to 1 |
| `means_` | `(k, p)` float | `μ` |
| `covariances_` | `(k, p, p)` float | `Σ`, symmetric positive definite (floor included) |
| `log_likelihood_history_` | `(n_iter_ + 1,)` float | `ℓ/n` per M-step of the best run, non-decreasing |
| `lower_bound_` | float | `ℓ/n` at the fitted parameters (scikit-learn's name) |
| `n_iter_`, `converged_` | int, bool | Of the best run |
| `run_log_likelihoods_` | `(n_init,)` float | Final `ℓ/n` of each run |
| `n_features_in_` | int | `p` |

### Contracts

- `ℓ` is reported per example (`ℓ/n`), like scikit-learn's `score` and
  `lower_bound_`, so values compare across data sizes. The notes' `ℓ` is
  `n` times it.
- From the same `θ⁽⁰⁾`, with `tol = 0` and the same `max_iter`, the
  fitted parameters and `score` match scikit-learn's
  `GaussianMixture(covariance_type="full")` given `weights_init`,
  `means_init` and `precisions_init = Σ⁻¹` (both run exactly `max_iter`
  M-steps). With `tol > 0` the two stop at different steps: scikit-learn
  measures the change one step later.
- `X` and an `init` tuple are copied and never modified.

### Dependencies

NumPy; `mlfs.mixture.base` (`init_centroids`); `mlfs.core.numerics`
(`cholesky`, `solve_triangular`, `logsumexp`); `mlfs.core.kernels`
(`squared_distances`, for the nearest-mean start); `mlfs.core.validation`
(`check_X`). Does not import `kmeans.py`.

## Tests

`tests/test_gmm.py`, on 2-d data from a known 3-component mixture with
elongated covariances, and on 4-d overlapping data.

1. **Agreement with scikit-learn.** From the same `θ⁽⁰⁾` (our
   `k-means++` start), with `tol = 0` and `max_iter ∈ {1, 5, 50}`:
   `weights_`, `means_`, `covariances_` to `1e-8` relative and `score` to
   `1e-10`; `predict_proba` to `1e-8`. Also `log_gaussian` against
   `scipy.stats.multivariate_normal.logpdf` to `1e-10`.
2. **EM never decreases `ℓ` (11.13).**
   - `log_likelihood_history_` is non-decreasing with `reg_covar = 0`
     (to `1e-12` relative) and with the default floor (to `1e-9`), over
     several starts and both data sets.
   - The chain, per step: `ELBO(Q, θ⁽ᵗ⁾) = ℓ(θ⁽ᵗ⁾)` at the E-step's `Q`;
     `ELBO(Q, θ⁽ᵗ⁺¹⁾) ≥ ELBO(Q, θ⁽ᵗ⁾)` after the M-step;
     `ℓ(θ⁽ᵗ⁺¹⁾) ≥ ELBO(Q, θ⁽ᵗ⁺¹⁾)`.
   - `ELBO ≤ ℓ` for random (Dirichlet) `Q` (Jensen, 11.10).
3. **M-step is the maximiser.** With hard one-hot `resp`, `m_step` gives
   the notes' known-`z` estimates (the GDA formulas: class frequencies,
   means and maximum-likelihood covariances, to `1e-12`); and the ELBO
   at `m_step`'s output beats small perturbations of each parameter.
4. **Numerics.** Points 1000 standard deviations away give finite
   responsibilities summing to 1 (log-sum-exp); a component given a single
   point keeps a positive-definite covariance thanks to the floor;
   `log_gaussian` raises `ValueError` on a singular `Σ` with no floor.
5. **Behaviour.** Recovers the parameters of the 3-component data (means
   to `0.25`, covariances to `0.5`, weights to the sample proportions within `0.03`,
   up to relabelling);
   `n_init` keeps the best of `run_log_likelihoods_`; `predict` is the
   argmax of `predict_proba`; `score` is the mean of `score_samples`;
   invalid arguments, a bad `init` tuple, `k > n` and use before `fit`
   raise; inputs are not modified; the same `seed` gives the same fit.

## Code walkthrough

Read it in the order of the notes: the density, the E-step, the M-step,
the bound, then the loop and the class.

### `log_gaussian(X, means, covariances)`

```python
for j:
    L = cholesky(Σ_j)                          # Σ_j = L Lᵀ
    Z = solve_triangular(L, (X − μ_j)ᵀ)        # (p, n), L⁻¹(x − μ_j)
    out[:, j] = −½ Σ Z² − Σ log diag L − (p/2) log 2π
```

`(x − μ)ᵀΣ⁻¹(x − μ) = ‖L⁻¹(x − μ)‖²` and `log|Σ| = 2 Σ log diag L`, so the
density needs one factorisation and one triangular solve per component,
all `n` points at once (`core.numerics.solve_triangular` takes the `n`
columns as right-hand sides). A `LinAlgError` from `cholesky` becomes a
`ValueError` that names `reg_covar`.

### `e_step`: `w_j⁽ⁱ⁾ = p(z⁽ⁱ⁾ = j | x⁽ⁱ⁾)`

```python
log_ρ = log φ + log_gaussian(X, μ, Σ)          # log p(x⁽ⁱ⁾, z⁽ⁱ⁾ = j), (n, k)
log_px = logsumexp(log_ρ, axis=1)              # log p(x⁽ⁱ⁾)
return log_ρ − log_px, mean(log_px)            # log w, ℓ/n
```

The notes' Bayes rule, in logs. `logsumexp` subtracts each row's largest
`log ρ` before exponentiating, so a point a thousand standard deviations
from every mean (all `log ρ` near −10⁶) still gets responsibilities that
sum to 1. The normaliser is the per-example log-likelihood, so `ℓ` comes
free with every E-step.

### `m_step`: the notes' updates

```python
n_j = Σᵢ w_j⁽ⁱ⁾ + 10ε
φ_j = n_j / n
μ_j = Σᵢ w_j⁽ⁱ⁾ x⁽ⁱ⁾ / n_j                      # resp.T @ X
Σ_j = Σᵢ w_j⁽ⁱ⁾ (x⁽ⁱ⁾ − μ_j)(x⁽ⁱ⁾ − μ_j)ᵀ / n_j + reg_covar·I
```

The covariance is `(w_j ⊙ Dᵀ) D / n_j` with `D = X − μ_j`, a weighted
scatter matrix in one product; the floor goes on the diagonal through
`flat[::p + 1]`. With one-hot `resp` this is GDA's maximum-likelihood
fit with `z` as the labels (a test checks it), which is the notes' point
about EM "pretending the guesses were correct".

### `elbo`

`Σᵢⱼ w_j⁽ⁱ⁾ (log p(x⁽ⁱ⁾, z⁽ⁱ⁾ = j) − log w_j⁽ⁱ⁾) / n`, skipping `w = 0`
terms (their limit is 0). It recomputes `log ρ` rather than sharing
`e_step`'s, so the tests can evaluate it at any `(Q, θ)` pair.

### `init_params` and `em`

`init_params` with a name takes means from `mixture.base.init_centroids`,
hard-assigns each point to its nearest mean (a one-hot `resp`, as in
k-means' assign step) and runs `m_step` once, so `θ⁽⁰⁾` has sensible
weights and covariances. With a tuple, `_check_params` validates shapes,
that the weights are a distribution, and that each covariance is
symmetric and has a Cholesky factor.

```python
log_w, ℓ₀ = e_step(θ⁽⁰⁾)
repeat max_iter times:
    θ = m_step(X, exp(log_w), reg_covar)
    log_w, ℓ = e_step(θ)
    stop if |ℓ − ℓ_prev| < tol
```

Every `history` entry is `ℓ/n` at the parameters stored at the same
index of the paths, and the loop ends on an E-step, so `resp` is the
posterior at the returned `θ` and no extra pass is needed. scikit-learn's
loop records the likelihood before its M-step, which is why the two
agree exactly only when both run a fixed number of steps (`tol = 0`).

### `GaussianMixture`

`fit` draws every restart's start from one `Generator` and keeps the run
with the largest final `ℓ/n`. The prediction methods share `_e_step`,
which returns `log ρ` and `log p(x)`: `predict_proba` is
`exp(log ρ − log p(x))`, `predict` the row-wise `argmax` of `log ρ` (the
normaliser does not change it), `score_samples` is `log p(x)` and
`score` its mean.

### What the tests show

- From the same start, after 1, 5 and 50 M-steps, weights, means and
  covariances match scikit-learn's `GaussianMixture` to `1e-8`, and
  `score` to `1e-10`.
- `ℓ` never decreases, with and without the floor; and each link of the
  notes' chain (11.13) holds separately: the ELBO equals `ℓ` at the
  E-step's `Q`, the M-step raises the ELBO, and `ℓ ≥ ELBO` at the new
  `θ`. Random Dirichlet `Q`s stay below `ℓ` (Jensen).
- The M-step's output beats random perturbations of each parameter on
  the ELBO, and with known `z` it is GDA's estimate to `1e-12`.

### Changes from the design

- `EMResult` gained `weights_path`, so a run's starting parameters can be
  read back (the experiment draws them).
- The recovery test compares the fitted weights with the sample's own
  component proportions, not the generating ones (600 draws put them up to
  0.04 apart), and uses tolerances of `0.25` for means and `0.5` for
  covariances: the elongated components overlap, so EM's maximum-likelihood
  fit is not the generating one even with the right labels.
