# `experiments/generative_learning_curve.py`

Status: Design
Module: 3, generative classifiers (the module's experiment, step 5)
Derivation: notes 4.1.3 (GDA and logistic regression)

## Purpose

Produce Module 3's figure: **learning curves of GDA (`LDA`) against
logistic regression**, the plan's "learning-curve plot against logistic
regression on small samples". It tests the claim of notes 4.1.3 from both
sides:

- **Left panel: the GDA assumptions hold.** `x | y` is Gaussian with a
  shared covariance, so `p(y | x)` is exactly logistic and both models
  are correctly specified. GDA makes the stronger assumption and should
  need fewer examples to reach a given error: its curve should sit below
  logistic regression's at small `n`, and the two should meet near the
  Bayes error as `n` grows.
- **Right panel: they do not.** The notes' own example: each feature is
  Poisson given the class, `xⱼ | y = k ~ Poisson(λ_{kj})`, independently.
  Then `p(y = 1 | x)` is still exactly logistic (its log-odds are
  `Σⱼ xⱼ log(λ_{1j}/λ_{0j}) − Σⱼ (λ_{1j} − λ_{0j}) + log(φ/(1−φ))`), so
  logistic regression is correctly specified, but GDA fits Gaussians with
  a shared covariance to skewed counts whose variance differs by class.
  Logistic regression should win for large `n`, and GDA's curve should
  level off above the Bayes error.

Each curve is the mean test error over repeated draws of a training set
of size `n` (a fresh test set of 5000 per draw is not needed; one large
test set per panel is enough, since only the training set varies), with
a shaded band of ± one standard error. A dashed line marks the Bayes
error, estimated by classifying the test set with the true log-odds.

**What to predict before running.** Where do the two curves cross on the
right panel, if at all? And on the left, how large is GDA's advantage at
the smallest `n` compared with the gap between either model and the Bayes
error?

Logistic regression is fitted with a tiny ridge, `alpha = 1e-3` (on the
averaged loss), only so that it has a finite optimum when a small training
set happens to be linearly separable. `LDA` is the plain MLE; the smallest
training size is kept above `p + 2` so its covariance is invertible.

Out of scope: naive Bayes (its features are discrete, and its comparison
with logistic regression is the same story), QDA, real data (`scikit-learn`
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
| `rates[k]` (Poisson panel) | `λ_k` (the notes' `λ₀`, `λ₁`) | Per-feature Poisson means of class `k` |
| `log_odds(X)` | `θᵀx` | The true log-odds, used for the Bayes error |

### Public interface

```python
def gaussian_problem(p=10, seed=0) -> Problem
def poisson_problem(p=10, seed=0) -> Problem
def learning_curve(problem, sizes, n_reps=100, n_test=5000, seed=0) -> dict
def plot(curves, path) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `Problem` (dataclass)

One synthetic binary problem with known truth: `name` (the panel title),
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

#### `learning_curve(problem, sizes, n_reps=100, n_test=5000, seed=0)`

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

Two panels (one per problem, `curves` maps the problem name to
`learning_curve`'s output): test error against training size on a log
`x` axis, one line with a standard-error band per model, a dashed
horizontal line at the Bayes error. Saves a PNG to `path`. Imports
matplotlib inside the function, so the rest of the script works without
it.

#### `main(argv=None)`

Command line: `python experiments/generative_learning_curve.py [--out
PATH] [--reps N] [--seed N]`. Runs both problems with the default sizes
`(15, 20, 30, 50, 100, 200, 500, 1000, 2000)` and writes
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

- Both problems: `sample` returns `(n, p)` and labels in `{0, 1}` with
  both classes present at `n = 200`; `log_odds` is the true log-odds: on
  the Gaussian problem it equals the log-ratio of the two densities
  computed with `scipy.stats.multivariate_normal`, on the Poisson problem
  with `scipy.stats.poisson`, to `1e-10`.
- `learning_curve` with two sizes and five repetitions returns arrays of
  the right shapes, errors in `[0, 1]`, and a Bayes error below every
  model's mean error at the larger size minus `0.02` (a learned model
  cannot beat the Bayes classifier except by test-set noise).
- A size of `p + 2` raises `ValueError`.
- `plot` writes a non-empty PNG (skipped without matplotlib).

## Code walkthrough

*Added after implementation.*
