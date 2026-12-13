# `experiments/generative_learning_curve.py`

Status: Walkthrough done
Module: 3, generative classifiers (the module's experiment, step 5)
Derivation: notes 4.1.3 (GDA and logistic regression)

## Purpose

Produce Module 3's figure: **learning curves of GDA (`LDA`) against
logistic regression**, the plan's "learning-curve plot against logistic
regression on small samples". It tests the claim of notes 4.1.3 from both
sides:

Three panels. On every problem `p(y | x)` is exactly logistic, so
logistic regression is always correctly specified; what changes is
whether GDA's Gaussian assumption is true.

- **Left: the GDA assumptions hold.** `x | y` is Gaussian with a shared
  covariance. GDA makes the stronger assumption and should need fewer
  examples to reach a given error; both should meet near the Bayes error
  as `n` grows.
- **Middle: the notes' own example.** Each feature is Poisson given the
  class, `xⱼ | y = k ~ Poisson(λ_{kj})`, independently. The log-odds are
  `Σⱼ xⱼ log(λ_{1j}/λ_{0j}) − Σⱼ (λ_{1j} − λ_{0j})`, linear in `x`, but
  GDA fits Gaussians with a shared covariance to counts. The notes say
  GDA "may (or may not) do well" here.
- **Right: GDA misspecified badly.** Exponential features,
  `xⱼ | y = k ~ Exponential(rate λ_{kj})`, which also give linear
  log-odds, `Σⱼ (λ_{0j} − λ_{1j}) xⱼ + Σⱼ log(λ_{1j}/λ_{0j})`, but are
  skewed and have class variances `1/λ²` that differ by up to 64 times.
  GDA's boundary `Σ⁻¹(μ₁ − μ₀)` then weights the features wrongly, so its
  error should level off above the Bayes error while logistic
  regression's keeps falling towards it.

The design first had only the Gaussian and Poisson panels. A prototype
showed that on Poisson counts LDA reaches the Bayes error as fast as
logistic regression (with several rate settings: LDA's implied boundary
is close to the true one), so the Poisson panel alone could not show the
"logistic regression is more robust" half of 4.1.3. The exponential panel
was added for that, and the Poisson panel kept as the notes' example.

Each curve is the mean test error over repeated draws of a training set
of size `n` (one test set of 20 000 per panel, shared by every training
set, so model comparisons are paired), with
a shaded band of ± one standard error. A dashed line marks the Bayes
error, estimated by classifying the test set with the true log-odds.

**What to predict before running.** On the left, does GDA win at every
`n`, including the smallest (15 examples for 10 features)? On the right,
where does GDA's curve level off?

Logistic regression is fitted with a tiny ridge, `alpha = 1e-3` (on the
averaged loss), only so that it has a finite optimum when a small training
set happens to be linearly separable. `LDA` is the plain MLE; the smallest
training size is kept above `p + 2` so its covariance is invertible.

Out of scope: naive Bayes (its comparison with logistic regression is the
same story), QDA, real data (`scikit-learn`
may appear only in tests, so its bundled data sets are not used, and the
plan's MNIST and Adult loaders do not exist yet), and the
asymptotic-efficiency theory itself.

## Structures

### Notation

| Code | Notes (4.1.3) | Meaning |
|---|---|---|
| `n` (training size) | `n` | Examples used to fit |
| `p` | `d` | Features |
| `LDA` | GDA | Shared-covariance Gaussian model |
| `truth["rates"][k]` (Poisson, exponential) | `λ_k` (the notes' `λ₀`, `λ₁`) | Per-feature rates of class `k` |
| `log_odds(X)` | `θᵀx` | The true log-odds, used for the Bayes error |

### Public interface

```python
def gaussian_problem(p=10, seed=0) -> Problem
def poisson_problem(p=10, seed=0) -> Problem
def exponential_problem(p=10, seed=0) -> Problem
PROBLEMS = (gaussian_problem, poisson_problem, exponential_problem)
def learning_curve(problem, sizes=SIZES, n_reps=100, n_test=20_000, seed=0) -> dict
def plot(curves, path) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `Problem` (dataclass)

One synthetic binary problem with known truth: `name` (the panel title),
`p`, `truth` (a dict of the generating parameters, for the tests),
`sample(n, rng) -> (X, y)` (draws `n` labelled examples with
`p(y = 1) = 0.5`), and `log_odds(X) -> (n,)` (the true
`log p(y=1|x)/p(y=0|x)`, so `log_odds(X) > 0` is the Bayes classifier).

#### `gaussian_problem(p=10, seed=0)`

The GDA model of notes 4.1.2: `x | y = k ~ N(μₖ, Σ)` with a random
covariance `Σ = AAᵀ/p + 0.5I` and means `±δ/2` along a random direction,
with `δ` set so the Mahalanobis distance between the means is 2.5
(Bayes error `Φ(−1.25)`, about 10.6%). Returns a `Problem` whose
`log_odds` is the linear function of 4.1.3.

#### `poisson_problem(p=10, seed=0)`

The notes' Poisson example: `xⱼ | y = k ~ Poisson(λ_{kj})` independently,
with `λ_{0j}` drawn from `[1, 4]` and `λ_{1j} = λ_{0j}·r_j` for ratios
`r_j` drawn from `[0.6, 1.6]`. Returns a `Problem` whose `log_odds` is
linear in `x` (above).

#### `learning_curve(problem, sizes=SIZES, n_reps=100, n_test=20_000, seed=0)`

For each training size in `sizes`, draws `n_reps` training sets (redrawing
any set that lacks a class), fits `generative.LDA` and
`glm.LogisticRegression(alpha=1e-3)` on each, and records their error on
one shared test set of `n_test` examples.

- **Returns:** a dict with `"sizes"` `(m,)`, `"bayes"` (a float, the
  Bayes classifier's test error), and for each model label a dict with
  `"mean"` and `"se"` `(m,)` arrays of test error.
- **Raises:** `ValueError` if a size is at most `p + 2` (LDA's covariance
  would be singular too often).

#### `plot(curves, path)`

One panel per problem (`curves` maps the problem name to
`learning_curve`'s output): test error against training size, both axes
logarithmic (so the gap to the Bayes error is visible at large `n`), one line with a standard-error band per model, a dashed
horizontal line at the Bayes error. Saves a PNG to `path`. Imports
matplotlib inside the function, so the rest of the script works without
it.

#### `main(argv=None)`

Command line: `python experiments/generative_learning_curve.py [--out
PATH] [--reps N] [--seed N]`. Runs the three problems with the default sizes
`SIZES = (15, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000)` and writes
`experiments/generative_learning_curve.png`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_error(model, X, y)` | `1 − model.score(X, y)` |
| `_fit_both(X, y)` | Fits the two models on one training set and returns them in label order |

### Contracts

- Seeded: the same `seed` gives the same figure.
- Uses only `mlfs` models and NumPy (matplotlib for the plot); no
  scikit-learn.

### Dependencies

`mlfs.generative.gda` (`LDA`), `mlfs.glm.logistic` (`LogisticRegression`),
NumPy, matplotlib. An experiment script may import from several model
packages; the no-cross-import rule is for the packages themselves.

## Tests

`tests/test_experiment_generative_learning_curve.py`, small and fast:

- Every problem: `sample` returns `(n, p)` and labels in `{0, 1}` with
  both classes present at `n = 200`; `log_odds` is the true log-odds,
  the log-ratio of the class densities built from `truth` with
  `scipy.stats.multivariate_normal`, `scipy.stats.poisson` and
  `scipy.stats.expon`, to `1e-10`; the Gaussian means are 2.5 apart in
  Mahalanobis distance.
- `learning_curve` with two sizes and five repetitions returns arrays of
  the right shapes, errors in `[0, 1]`, and a Bayes error below every
  model's mean error at the larger size minus `0.02` (a learned model
  cannot beat the Bayes classifier except by test-set noise).
- A size of `p + 2` raises `ValueError`.
- `plot` writes a non-empty PNG (skipped without matplotlib).

## Code walkthrough

### The problems

Each `*_problem` function builds its parameters once from its own seeded
generator and returns a `Problem` whose `sample` closes over them, so
the truth is fixed while each call to `sample` draws from the caller's
generator. `log_odds` is written out from the parameters (the 4.1.3
footnote's `θ` for the Gaussian; the Poisson and exponential log-ratios
above), and `truth` exposes the parameters so the test can rebuild the
densities with scipy.

`gaussian_problem` scales a random direction `u` so that
`uᵀΣ⁻¹u = 2.5²`, and puts the means at `±u/2`: equal priors, so the
Bayes error is `Φ(−1.25) ≈ 10.6%` (10.5% on the test set).

### `learning_curve`

One test set per problem, drawn first. For each size and repetition: a
fresh training set (redrawn if it has one class), then `_fit_both` fits
`LDA()` and `LogisticRegression(alpha=1e-3)` and records `1 − score` on
the test set. The Bayes error is the error of `log_odds(X) > 0` on the
same test set. Means and standard errors (`ddof = 1`) over repetitions
are returned per model.

### `plot` and `main`

Log-log axes with percentage tick labels, one band of ± one standard
error per model, the Bayes error dashed. `main` prints every mean so the
numbers below can be checked without opening the figure. The full run
(100 repetitions, three problems) takes about 25 seconds.

### What the figure shows

Test error (mean over 100 training sets), seed 0:

| n | 15 | 30 | 100 | 500 | 5000 | Bayes |
|---|---|---|---|---|---|---|
| Gaussian: LDA | 28.5% | 18.1% | 12.8% | 11.0% | 10.5% | 10.5% |
| Gaussian: logistic | 23.5% | 19.3% | 13.6% | 11.1% | 10.5% | |
| Poisson: LDA | 39.9% | 31.7% | 25.6% | 23.5% | 22.9% | 22.9% |
| Poisson: logistic | 36.9% | 32.8% | 25.7% | 23.6% | 23.0% | |
| Exponential: LDA | 21.3% | 9.6% | 4.9% | 3.6% | 3.2% | 1.8% |
| Exponential: logistic | 10.6% | 7.5% | 4.1% | 2.4% | 2.0% | |

- **Left:** GDA wins from about 30 examples up to a few hundred, as 4.1.3
  predicts, but **loses at 15 and 20**: with 15 examples and 10 features
  the pooled covariance has only 13 degrees of freedom, so `Σ̂⁻¹` is
  badly inflated (LDA estimates `p(p+1)/2 = 55` covariance entries from
  15 points). Part of logistic regression's edge there may be its tiny
  ridge (`alpha = 1e-3`), which keeps separable samples finite; the
  figure does not separate the two effects.
- **Middle:** the curves are almost on top of each other; on Poisson
  counts LDA's misspecification costs nothing visible.
- **Right:** logistic regression is better at every `n`, and LDA levels
  off at about 3.2% against a Bayes error of 1.8%, while logistic
  regression reaches 2.0% by `n = 5000`.

### Changes from the design

- **A third panel** (exponential features), because the Poisson panel
  did not show GDA failing (see Purpose).
- `n_test` 20 000 instead of 5000, so the right panel's 1 to 3% errors
  are resolved; sizes extended to 5000 to show the asymptotes; log `y`
  axis.
- `Problem` gained `p` and `truth`, and the test file registers the
  script in `sys.modules` before running it, because a dataclass looks
  up its module there.
