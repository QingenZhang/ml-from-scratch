# `experiments/svm_decision_boundary.py`

Status: Walkthrough done
Module: 4, kernels and SVM (the module's experiment, step 5)
Derivation: notes 5.4 (the Gaussian kernel as a similarity), 6.7 (the
role of `C`), 6.6 (support vectors)

## Purpose

Produce Module 4's figure: **the RBF-kernel SVM's decision boundary on a
grid of `γ` and `C`**, with the margins and the support vectors drawn. It
shows the two knobs of the kernel SVM and what each does to the
boundary, the margin and the number of support vectors:

- **`γ` (rows)** sets the kernel's width (`K(x, z) = exp(−γ‖x − z‖²)`,
  the notes' `γ = 1/(2σ²)`). Small `γ`: every point is "similar" to
  every other, the boundary is nearly linear and underfits a ring. Large
  `γ`: each point is similar only to itself, the boundary wraps
  individual points and overfits.
- **`C` (columns)** is the price of a margin violation (6.7). Small `C`:
  a wide, soft margin with many support vectors (every point inside the
  margin has `α = C`). Large `C`: a hard, narrow margin that bends to
  fit noisy points, with fewer support vectors on a separable-looking
  set.

Data: a 2-d problem that no line separates, a noisy disc (class 0)
inside a noisy ring (class 1), with 5% of labels flipped, `n = 200` to
train and 5 000 to test. Each panel's title gives the number of support
vectors and the test error, so the bias-variance trade-off of the two
knobs (notes 8.1) is readable from the titles.

The plan asks for real data. Earlier modules use synthetic data too
(the dataset loaders do not exist yet), and a decision boundary is only
drawable in 2-d; a 2-d synthetic set is the one where the picture is the
point.

**What to predict before running.** Which panel has the most support
vectors, and which the lowest test error? For `γ = 10`, `C = 100`, how
far is the training error from the test error?

Out of scope: kernel ridge (it has no boundary to draw), Pegasos (linear
only), a cross-validated choice of `(γ, C)`, other kernels.

## Structures

### Notation

| Code | Notes | Meaning |
|---|---|---|
| `gamma` | `γ = 1/(2σ²)` (5.4, Gaussian kernel) | RBF width |
| `C` | `C` (6.7) | Soft-margin penalty |
| `n_sv` | support vectors (6.6) | `len(model.support_)` |
| `decision_function = 0`, `±1` | `wᵀφ(x) + b = 0`, `= ±1` (6.3) | Boundary and margins |

### Public interface

```python
GAMMAS = (0.1, 1.0, 10.0)
CS = (0.1, 1.0, 100.0)
def ring_data(n, noise=0.25, flip=0.05, rng=None) -> tuple[np.ndarray, np.ndarray]
def fit_grid(X, y, X_test, y_test, gammas=GAMMAS, Cs=CS) -> list[dict]
def plot(results, X, y, path) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `ring_data(n, noise=0.25, flip=0.05, rng=None)`

Draws `n` points: half at radius `U(0, 1)` (class 0), half at radius
`U(1.5, 2.5)` (class 1), at uniform angles, plus Gaussian noise of
standard deviation `noise`; then flips a fraction `flip` of the labels.
Returns `X` `(n, 2)` and `y` `(n,)` in `{0, 1}`. `rng` is a
`np.random.Generator` (default seed 0).

#### `fit_grid(X, y, X_test, y_test, gammas=GAMMAS, Cs=CS)`

Fits `svm.SVC(kernel="rbf", gamma=γ, C=C)` for every pair (row-major:
`γ` outer, `C` inner).

- **Returns:** a list of dicts with keys `gamma`, `C`, `model` (the
  fitted `SVC`), `n_sv`, `train_error`, `test_error`.

#### `plot(results, X, y, path)`

A `len(gammas) × len(Cs)` grid of panels. Each shows the training points
coloured by class, the decision regions (sign of `decision_function` on a
200 × 200 grid, lightly shaded), the boundary (`f = 0`, solid) and the
margins (`f = ±1`, dashed), and rings the support vectors. Titles:
`γ, C`, `n_SV`, test error. Saves a PNG to `path`; imports matplotlib
inside the function.

#### `main(argv=None)`

Command line: `python experiments/svm_decision_boundary.py [--out PATH]
[--seed N]`. Draws the data, fits the grid, prints a table of `γ`, `C`,
`n_SV`, train and test error, and writes
`experiments/svm_decision_boundary.png`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_error(model, X, y)` | `1 − model.score(X, y)` |

### Contracts

- Seeded: the same `seed` gives the same figure and table.
- Uses only `mlfs` and NumPy (matplotlib for the plot).

### Dependencies

`mlfs.svm.SVC`; NumPy; matplotlib (plot only).

## Tests

`tests/test_experiment_svm_decision_boundary.py`:

1. `ring_data` shapes, labels in `{0, 1}`, both classes present, and the
   class-0 radii are smaller on average than the class-1 radii.
2. `fit_grid` on a small sample (`n = 60`, a 2 × 2 grid) returns one
   entry per pair, in row-major order, with errors in `[0, 1]` and `n_sv`
   equal to `len(model.support_)`; the smaller `C` has at least as many
   support vectors at a fixed `γ`.
3. `plot` writes a non-empty PNG (skipped without matplotlib).

## Code walkthrough

`ring_data` alternates the classes (`y = arange(n) % 2`), draws radii
and angles, adds Gaussian noise and flips 5% of labels. `fit_grid` is a
double loop over `γ` and `C` that fits `svm.SVC` with the default
`tol = 1e-3` (the notes' suggested range) and records support-vector
counts and errors. `plot` evaluates `decision_function` once per panel on
a 200 × 200 grid and draws the shaded regions (`contourf` of `f > 0`), the
three level sets `f = −1, 0, 1` (`contour`), the points and ringed
support vectors. The whole script runs in about a second.

### Results (seed 0)

| γ | C | SVs | Train error | Test error |
|---|---|---|---|---|
| 0.1 | 0.1 | 196 | 0.160 | 0.162 |
| 0.1 | 1 | 93 | 0.070 | 0.079 |
| 0.1 | 100 | 49 | 0.065 | 0.082 |
| 1 | 0.1 | 119 | 0.090 | 0.092 |
| 1 | 1 | 63 | 0.070 | 0.083 |
| 1 | 100 | 44 | 0.035 | 0.118 |
| 10 | 0.1 | 196 | 0.165 | 0.203 |
| 10 | 1 | 133 | 0.035 | 0.109 |
| 10 | 100 | 111 | 0.010 | 0.149 |

Two corners hold almost every point as a support vector, for opposite
reasons: at `γ = 0.1, C = 0.1` the margin is wider than the data, and at
`γ = 10, C = 0.1` the kernel is so narrow that `|f| < 1` almost
everywhere, so every point is inside the margin. At `γ = 10, C = 100`
the training error is 1% and the test error 15%, the overfitting corner.
The best test error is at moderate settings (`γ = 0.1, C = 1`). The
`γ = 0.1, C = 100` panel also shows a spurious class-0 region in the far
corner, where there is no data and the boundary is extrapolating.

### Changes from the design

None. The figure is
[`experiments/svm_decision_boundary.png`](../../experiments/svm_decision_boundary.png).
