# `experiments/glm_newton_vs_gd.py`

Status: Walkthrough done
Module: 2, GLMs (the module's experiment, step 5)
Derivation: notes 2.4 (Newton's method); the GD step-size bound from
`notes/glm.md`

## Purpose

Produce Module 2's figure, which shows the comparison the plan asks for:
**gradient descent against Newton's method (IRLS)** for logistic
regression, counted two ways, because iterations alone flatter line
search.

- **Left panel: convergence on one problem.** The suboptimality
  `J(θ_k) − J*` on a log scale against iteration `k`, for GD with the
  fixed step `1/L`, GD with backtracking line search started at `10/L`,
  and Newton. GD's curves are straight lines (linear convergence: the gap
  shrinks by a constant factor per step); Newton's bends sharply down once
  it is close (quadratic convergence: the number of correct digits roughly
  doubles per step).
- **Right panel: cost against conditioning.** For each solver, the work
  needed to reach `J − J* < 1e-8` against the condition number `κ` of the
  feature covariance, on log-log axes: **iterations** (solid lines) and
  **loss evaluations** (dashed lines; each backtracking trial is one). GD's
  cost grows in proportion to `κ`; Newton's stays flat.

**What the prototype showed, and what to predict before running.** A
throwaway prototype of the planned code, on the problem below (started
from all zeros; loss evaluations are estimated from its per-iteration
average):

| κ | Newton iterations | GD, fixed `1/L`: iterations / loss evals | GD, line search from `10/L`: iterations / loss evals |
|---|---|---|---|
| 1 | 4 | 26 / about 27 | 16 / about 75 |
| 100 | 4 | 1381 / about 1382 | 410 / about 1100 |

Line search wins on iterations but costs about 3 to 5 loss evaluations per
iteration, so on evaluations it is roughly level with the fixed step: the
right panel's dashed lines show that, and it is the reason both counts are
plotted. A second lesson from the prototype: started at `lr = 1` (the
`GLM` default), line search took **4 times more** iterations than the
fixed step, because backtracking can only shrink a step and `1/L` was
about 3.4. That is the gate's "predict" question for this module: say
what the line-search curve does when its starting step drops from `10/L`
to `1`, then run it.

Out of scope: wall-clock time (one Newton step costs a `d × d` solve
against GD's matrix-vector products, so the trade-off depends on `d`),
SGD, and real data. Synthetic data makes `κ` a dial; on a real data set it
would be a single uncontrolled point. Softmax and Poisson are left out to
keep the figure about one idea.

## Structures

### Public interface

```python
def make_problem(kappa, n=1000, p=10, seed=0) -> tuple[np.ndarray, np.ndarray]
def run_solvers(X, y) -> dict
def cost_vs_kappa(kappas=(1, 10, 100, 1000), tol=1e-8, seed=0) -> dict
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

Builds the logistic loss once, as
`nll_objective(Bernoulli(), add_intercept(X), y[:, None])` (exactly the
loss `LogisticRegression` minimises), wraps it with `_counting` so every
loss evaluation is counted, and runs three optimisers from the same start
(`LogisticRegression`'s default: intercept `logit(ȳ)`, slopes zero):

- `optim.GradientDescent(lr=1/L, line_search=False)`, with
  `L = λ_max(AᵀA)/(4n)` (the Bernoulli weight is at most 1/4);
- `optim.GradientDescent(lr=10/L, line_search=True)`;
- `optim.Newton(tol=1e-8)`, as `LogisticRegression(solver="newton")`
  configures it.

The experiment calls `optim` directly, rather than
`LogisticRegression.fit`, only so that it can count evaluations; a test
checks that the Newton run lands on `LogisticRegression().fit(X, y)`.
Tolerances are tight (`tol=1e-12` for GD) so every run goes well past
`1e-8`. `J*` is the final loss of the Newton run.

- **Returns:** a dict mapping each solver label to `gap` (its
  `loss_history − J*`, floored at `1e-16` for the log axis) and `evals`
  (cumulative loss evaluations at each iteration, the same length as
  `gap`), plus `J*` and `L`.

#### `cost_vs_kappa(kappas=(1, 10, 100, 1000), tol=1e-8, seed=0)`

For each `κ`, calls `make_problem` and `run_solvers` and records, per
solver, the first iteration at which the gap is below `tol` and the
number of loss evaluations used up to that iteration (`NaN` for both if
the run's `max_iter` is reached first; the plot marks it).

- **Returns:** a dict with `kappas` and, per solver, arrays `iterations`
  and `evals`.

#### `plot(single, sweep, path)`

Draws the two panels described in Purpose with matplotlib and saves a PNG
to `path`. The left panel uses the `κ = 100` problem from `run_solvers`;
the right panel uses `cost_vs_kappa`. Each solver keeps one colour across
both panels.

#### `main(argv=None)`

Command-line entry point: `python experiments/glm_newton_vs_gd.py
[--out experiments/glm_newton_vs_gd.png] [--seed 0]`. Runs both
computations and calls `plot`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_counting(objective)` | Returns a copy of an `Objective` whose `loss` increments a counter, and whose `grad` (called once per iteration by both optimisers) records the counter's current value, giving cumulative evaluations per iteration |
| `_first_below(gaps, tol)` | Index of the first entry below `tol`, or `NaN` |

### Contracts

- Deterministic for a given `seed`.
- Uses only `mlfs` and NumPy for the computation; matplotlib only in
  `plot` (the `experiments` extra in `pyproject.toml`).
- Runs in a few seconds; the `κ = 1000` fixed-step GD run is the slow one
  (about 13 000 cheap iterations).

### Dependencies

`mlfs.glm.base.nll_objective`, `mlfs.glm.logistic.Bernoulli` and
`LogisticRegression` (for the start and the cross-check),
`mlfs.core.validation.add_intercept`, `mlfs.core.optim`, NumPy, matplotlib.

## Tests

`tests/test_experiment_glm_newton_vs_gd.py`, a small shape-and-sanity test
like Module 1's experiment test, with `kappas=(1, 10)` and `n = 200` to
keep it fast:

- `make_problem` returns the requested shapes and binary labels, and the
  eigenvalue ratio of the feature covariance is within a factor of 2 of
  `kappa`;
- every `gap` sequence from `run_solvers` is non-negative and
  non-increasing, and every `evals` sequence is non-decreasing, with at
  least one evaluation per iteration;
- the Newton run's parameters equal `LogisticRegression().fit(X, y)`'s to
  `1e-8`;
- Newton's iteration count is below 10 at both `κ`, and fixed-step GD's at
  `κ = 10` is larger than at `κ = 1`;
- `plot` writes a non-empty PNG to a temporary path (skipped if
  matplotlib is not installed).

## Code walkthrough

### `make_problem`

Scales `sⱼ = logspace(0, −½·log₁₀ κ, p)`, i.e. from 1 down to `1/√κ`, so
the per-feature variances span a factor of `κ`. True weights are
`0.5·w/s`, so `sⱼ·θⱼ` (each feature's contribution to the logit) is the
same size whatever the scale.

### `_counting` and `run_solvers`

`_counting` returns `dataclasses.replace(objective, loss=…, grad=…)`: a
copy whose `loss` increments a counter and whose `grad` appends the
counter's current value to a log. Both optimisers call `grad` exactly once
per iteration, at the start, so log entry `k` is the number of loss
evaluations spent to reach `loss_history[k]`. When a run ends without a
final `grad` call (Newton hitting `max_iter`), the log is padded with the
final count so it has the same length as the history.

`run_solvers` builds `nll_objective(Bernoulli(), A, y[:, None])` once,
computes `L = λ_max(AᵀA)/(4n)`, takes the start from
`LogisticRegression._initial_theta`, and runs fixed-step GD (`1/L`),
line-search GD (from `10/L`), both with `tol=1e-12` and
`max_iter=100 000`, and `optim.Newton(tol=1e-8)`. `J*` is Newton's final
loss; gaps are floored at `1e-16`.

### `cost_vs_kappa`, `plot`, `main`

`cost_vs_kappa` reads off, per solver and `κ`, the first iteration with
gap below `tol` and the evaluation count at that iteration. `plot` draws
the left panel on a linear iteration axis with a log gap axis, so GD's
linear convergence is a straight line and Newton is a cliff, and the right
panel on log-log axes with solid lines for iterations and dashed for loss
evaluations. `main` prints the sweep and saves
`experiments/glm_newton_vs_gd.png`. The whole run takes about 5 seconds.

### Results (seed 0)

| κ | Newton iterations / evals | GD fixed `1/L` | GD line search from `10/L` |
|---|---|---|---|
| 1 | 4 / 5 | 26 / 27 | 16 / 46 |
| 10 | 4 / 5 | 153 / 154 | 45 / 124 |
| 100 | 4 / 5 | 1381 / 1382 | 410 / 1092 |
| 1000 | 4 / 5 | 13 392 / 13 393 | 3918 / 10 321 |

They reproduce the prototype's table. GD's cost grows by about 10 per
decade of `κ`, and line search saves iterations but spends 2.5 to 3 loss
evaluations per iteration, so on evaluations it is only slightly ahead of
the fixed step.

### Changes from the design

- `cost_vs_kappa` also takes `**problem` keyword arguments (passed to
  `make_problem`), so the test can use `n = 200`.
- `run_solvers` also returns each run's final `theta`, which the test
  compares with `LogisticRegression().fit`.
- The eigenvalue-ratio test draws `n = 2000` rather than 200: at `n = 200`
  the sample covariance of 10 features has a spread of about 2.5 even at
  `κ = 1`, from sampling noise alone.
- The "gap is non-increasing" check allows rises of up to `1e-15` for
  fixed-step GD. It has no strict-decrease guard, so once it reaches
  round-off level its loss can tick up by one ulp (`1.1e-16`). That made
  the first CI run fail on NumPy 2.5.5; locally the `1e-16` gap floor
  happened to hide it. Line search and Newton are still checked strictly.
