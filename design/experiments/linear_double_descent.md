# `experiments/linear_double_descent.py`

Status: Walkthrough done
Module: 1, linear regression (the module's experiment, step 5)
Derivation: notes 8.1 (bias-variance) and 8.2 (double descent); the ridge
penalty is notes 9.1

## Purpose

Produce Module 1's figure: **model-wise double descent** for linear
regression. Hold the training-set size `n` fixed, fit on the first `p` of
`D` available features for a range of `p`, and plot the test error against
`p`:

- with **minimum-norm least squares** (`LinearRegression(solver="svd")`),
  the test error falls, rises to a peak as `p` approaches `n`, then falls
  again once `p > n` (the overparameterised regime);
- with a **ridge penalty** (`Ridge(solver="svd")`), the peak shrinks or
  disappears, which is notes 8.2's point that the peak comes from the
  estimator, not from the data.

A second panel plots the norm of the fitted coefficients, which blows up at
`p ≈ n` for minimum-norm least squares (notes Figure 8.12, middle). That is
the mechanism: near `p = n` the smallest singular value of the training
design is close to 0, and dividing by it amplifies the noise.

Out of scope: sample-wise double descent (vary `n` at fixed `p`), random
features or neural networks, and real data. The plan asks for this figure
on synthetic data; it needs only Module 1 code.

## Structures

### Public interface

```python
def make_problem(rng, n_train=100, n_test=1000, n_features=400, noise=0.5)
    -> dict                              # X_train, y_train, X_test, y_test, coef

def double_descent_curves(ps, alphas=(0.0, 1.0, 10.0), n_trials=20, seed=0,
                          **problem_kwargs)
    -> dict                              # ps, alphas, test_mse, coef_norm

def plot(curves, path) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `make_problem(rng, n_train=100, n_test=1000, n_features=400, noise=0.5)`

Draws one synthetic regression problem. Features are i.i.d. standard
normal. The true coefficients decay as `±1/j` over all `n_features`
features and are scaled to `‖coef‖ = 1`. A model that sees only the
first `p` features is misspecified for `p < D`, and the unseen features act
as extra noise. The decay is what makes the classical U visible at small
`p`: the first few features carry most of the signal. Targets are `X @ coef + noise · ε`. No intercept.

- **Arguments:** `rng`, a NumPy `Generator`; the sizes and noise level.
- **Returns:** a dict with `X_train (n_train, D)`, `y_train`,
  `X_test (n_test, D)`, `y_test` and `coef (D,)`.

#### `double_descent_curves(ps, alphas=(0.0, 1.0, 10.0), n_trials=20, seed=0, **problem_kwargs)`

The experiment itself. For each trial it draws a fresh problem, and for
each `p` in `ps` and each `alpha` it fits on `X_train[:, :p]` and records
the test MSE and the coefficient norm. `alpha = 0` uses
`LinearRegression(solver="svd", fit_intercept=False)` (minimum-norm least
squares); `alpha > 0` uses `Ridge(alpha, solver="svd",
fit_intercept=False)`, whose `alpha` is on scikit-learn's sum-of-squares
scale. Results are averaged over trials.

- **Arguments:** `ps`, the feature counts (each `≤ n_features`);
  `alphas`, the penalties; `n_trials`, the number of independent problems;
  `seed`, for `np.random.default_rng`; `problem_kwargs`, passed to
  `make_problem`.
- **Returns:** a dict with `ps (k,)`, `alphas (m,)`, and `test_mse` and
  `coef_norm`, each `(m, k)`, the trial means.
- **Raises:** `ValueError` if some `p` exceeds `n_features`.

#### `plot(curves, path)`

Draws the two panels (test MSE on a log scale, coefficient norm on a log
scale, both against `p`, one line per `alpha`, a dashed vertical line at
`p = n_train`) and saves the figure to `path` at 150 dpi. Imports
matplotlib inside the function, so the rest of the file (and its test)
works without it; matplotlib is in the `experiments` extra only.

#### `main(argv=None)`

Command-line entry point: `python experiments/linear_double_descent.py
[--out PATH] [--trials N]`. Runs `double_descent_curves` on a grid of `p`
from 5 to 400 and calls `plot`. The default output is
`experiments/linear_double_descent.png`, next to the script.

### Contracts

- Deterministic: the same `seed` gives the same curves and figure.
- Uses only `mlfs` (NumPy); scikit-learn is not imported.

### Dependencies

NumPy, `mlfs.linear.ols.LinearRegression`, `mlfs.linear.ridge.Ridge`;
matplotlib in `plot` only.

## Tests

`tests/test_experiment_linear_double_descent.py` runs a small version (`n_train =
40`, 5 trials, a handful of `p` values) and checks the shape of the result,
which is the property the figure is meant to show:

- the minimum-norm test error at `p = n` is higher than both at `p = n/2`
  and at `p = 4n` (a peak, then a second descent);
- the minimum-norm coefficient norm is largest at `p = n`;
- ridge with `alpha = 10` has a lower test error than minimum-norm at
  `p = n`.

## Code walkthrough

**`make_problem`** builds the true coefficients as random signs times
`1/j`, normalised to unit norm. The test set is large (1000), so the test
MSE is an accurate estimate of the expected error.

**`double_descent_curves`** loops over trials, then over `p`, then over
`alpha`. Fitting on `X_train[:, :p]` is "a model with `p` parameters";
evaluating on `X_test[:, :p]` uses the same features. Both models are
fitted with the SVD solver, so `p > n` is handled the same way in both:
`LinearRegression` returns the minimum-norm interpolator, and `Ridge`
shrinks each singular direction by `s² / (s² + α)` instead of inverting it.
At `p ≈ n` the smallest `s` is tiny, so `1/s` (minimum norm) explodes while
`s / (s² + α)` stays bounded by `1 / (2√α)`. That one line of algebra is
the difference between the two curves.

**`plot`** uses log scales because the peak is orders of magnitude above
the rest of the curve. The dashed line at `p = n` marks the interpolation
threshold.

**`main`** parses two optional arguments and writes the PNG next to the
script by default, so `experiments/` holds both the script and its figure,
as `BUILD_PLAN.md` asks.

### What the figure shows

With `n = 100` and 20 trials, the minimum-norm test MSE falls from about
0.38 at `p = 5` to 0.34 at `p = 10` (the classical first descent), rises to
a spike of about 1e4 at `p = 100`, and falls back to about 1 by
`p = 200` (the second descent). Ridge at `alpha = 10` stays below 1.1
everywhere. With this misspecified signal, the second descent does not
reach the classical minimum. The notes say it can, but it does not have
to.

### Changes from the design

A first draft spread the true coefficients evenly (`±1/√D`). That gave the
peak and the second descent but no classical U, because every feature
mattered equally. The `1/j` decay was chosen after looking at that
version.
