# `experiments/glm_newton_vs_gd.py`

Status: Design
Module: 2, GLMs (the module's experiment, step 5)
Derivation: notes 2.4 (Newton's method); the GD step-size bound from
`notes/glm.md`

## Purpose

Produce Module 2's figure, which shows the comparison the plan asks for:
**gradient descent against Newton's method (IRLS)**, measured in
iterations, for logistic regression.

- **Left panel: convergence on one problem.** The suboptimality
  `J(θ_k) − J*` on a log scale against iteration `k`, for GD with the
  fixed step `1/L`, GD with backtracking line search, and Newton. GD's
  curve is a straight line (linear convergence: the gap shrinks by a
  constant factor per step); Newton's bends sharply down once it is close
  (quadratic convergence: the number of correct digits roughly doubles per
  step).
- **Right panel: iterations against conditioning.** Iterations to reach
  `J − J* < 1e-8` against the condition number `κ` of the feature
  covariance, on log-log axes. GD's count grows in proportion to `κ`;
  Newton's stays flat. A prototype of the planned code on the problem
  below gave Newton 4 iterations at every `κ` from 1 to 1000, and
  fixed-step GD 26, 153, 1381 and 13 392.

The figure is the visual form of the module's two invariants ("Newton
converges in under 10 iterations", "the log-likelihood never decreases")
and sets up the gate's "predict" step: what happens to each curve when the
features are rescaled.

Out of scope: wall-clock comparisons (one Newton step costs a `d × d`
solve against GD's matrix-vector products, so the trade-off depends on
`d`),
SGD, and real data. Synthetic data makes `κ` a dial; on a real data set it
would be a single uncontrolled point. Softmax and Poisson are left out to
keep the figure about one idea.

## Structures

### Public interface

```python
def make_problem(kappa, n=1000, p=10, seed=0) -> tuple[np.ndarray, np.ndarray]
def run_solvers(X, y) -> dict
def iterations_vs_kappa(kappas=(1, 10, 100, 1000), tol=1e-8, seed=0) -> dict
def plot(single, sweep, path) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `make_problem(kappa, n=1000, p=10, seed=0)`

Draws a binary classification problem whose features have covariance
condition number `kappa`. Column `j` of `X` is standard normal times a
scale `sⱼ`, with the scales log-spaced from 1 down to `1/√κ`, so
`XᵀX/n` has eigenvalues spread over a factor of about `κ`. The true
weights are `0.5·w/s` for standard normal `w`, so every feature
contributes a logit of similar size whatever its scale, and labels are
drawn from `Bernoulli(sigmoid(Xθ))` (classes overlap, so the MLE exists).

- **Arguments:** `kappa ≥ 1`; sizes; `seed` for a NumPy `Generator`.
- **Returns:** `(X, y)` with `X` `(n, p)` and `y` in `{0, 1}`.
- **Raises:** `ValueError` if `kappa < 1`.

#### `run_solvers(X, y)`

Fits `LogisticRegression` three ways from the same start, with tight
tolerances so each run goes well past `1e-8`:

- `solver="gd", line_search=False, lr=1/L`, with
  `L = λ_max(AᵀA)/(4n)` (the Bernoulli weight is at most 1/4);
- `solver="gd", line_search=True, lr=1.0`;
- `solver="newton"`.

`J*` is the final loss of the Newton run.

- **Returns:** a dict mapping each solver label to its `loss_history_ − J*`
  (floored at `1e-16` for the log axis), plus `J*` and `L`.

#### `iterations_vs_kappa(kappas=(1, 10, 100, 1000), tol=1e-8, seed=0)`

For each `κ`, calls `make_problem` and `run_solvers` and records the first
iteration at which each gap is below `tol` (`NaN` if the run's
`max_iter` is reached first, and the plot marks it).

- **Returns:** a dict with `kappas` and, per solver, an array of iteration
  counts.

#### `plot(single, sweep, path)`

Draws the two panels described in Purpose with matplotlib and saves a PNG
to `path`. The left panel uses the `κ = 100` problem.

#### `main(argv=None)`

Command-line entry point: `python experiments/glm_newton_vs_gd.py
[--out experiments/glm_newton_vs_gd.png] [--seed 0]`. Runs both
computations and calls `plot`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_first_below(gaps, tol)` | Index of the first entry below `tol`, or `NaN` |

### Contracts

- Deterministic for a given `seed`.
- Uses only `mlfs` and NumPy for the computation; matplotlib only in
  `plot` (the `experiments` extra in `pyproject.toml`).
- Runs in a few seconds; the `κ = 1000` GD run is the slow one (about
  13 000 cheap iterations).

### Dependencies

`mlfs.glm.logistic.LogisticRegression`, NumPy, matplotlib.

## Tests

`tests/test_experiment_glm_newton_vs_gd.py`, a small shape-and-sanity test
like Module 1's experiment test, with `kappas=(1, 10)` and `n = 200` to
keep it fast:

- `make_problem` returns the requested shapes and binary labels, and the
  eigenvalue ratio of the feature covariance is within a factor of 2 of
  `kappa`;
- every gap sequence from `run_solvers` is non-negative and
  non-increasing;
- Newton's iteration count is below 10 at both `κ`, and GD's at `κ = 10`
  is larger than at `κ = 1`;
- `plot` writes a non-empty PNG to a temporary path (skipped if
  matplotlib is not installed).

## Code walkthrough

*Added after implementation.*

### Changes from the design

*Added after implementation.*
