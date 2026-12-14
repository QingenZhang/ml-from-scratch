# `experiments/mixture_em.py`

Status: Walkthrough done
Module: 8, clustering and EM (the module's experiment, EM part; the
k-means part is [`mixture_kmeans`](mixture_kmeans.md))
Derivation: notes 11.1 (EM for a mixture of Gaussians, soft against hard
assignments), 11.3 (`ℓ` never decreases)

## Purpose

Produce Module 8's EM figure. It shows three things from notes ch. 11 on
one 2-d data set where the clusters are elongated and overlap:

1. **What EM does, step by step.** The fitted Gaussians (1- and
   2-standard-deviation ellipses) at the start, after a few iterations and
   at convergence, over the points coloured by their responsibilities, so
   points between two components show mixed colours (the notes' "soft"
   guesses).
2. **Soft and full-covariance against hard and spherical.** k-means with
   the same `k` on the same data. Its boundaries are the perpendicular
   bisectors between centroids, so it cuts elongated clusters across;
   the GMM follows their shape. Each panel's title gives the agreement
   with the true components (best relabelling).
3. **`ℓ` never decreases** (11.13), for every one of 20 starts, against
   the log-likelihood of the true parameters (dashed).

Data: three components in 2-d, `n = 600`, weights `(0.5, 0.3, 0.2)`, two
long thin Gaussians crossing at an angle and a round one beside them.

**What to predict before running.** How many iterations until `ℓ/n`
stops changing at `1e-6`? Will the converged `ℓ/n` be above or below the
true parameters' value? Which points will k-means get wrong?

Out of scope: choosing `k` (BIC), the k-means figure (its own script),
diagonal or tied covariances.

## Structures

### Notation

| Code | Notes (ch. 11) | Meaning |
|---|---|---|
| `TRUE` weights, means, covariances | `φ`, `μ`, `Σ` | Generating parameters |
| `history` | `ℓ(θ⁽ᵗ⁾) / n` | From `mixture.gmm.em` |
| responsibilities (colours) | `w_j⁽ⁱ⁾` | Mixed RGB of the component colours |

### Public interface

```python
TRUE = {"weights": ..., "means": ..., "covariances": ...}
def sample_mixture(n, weights, means, covariances, rng=None) -> tuple[np.ndarray, np.ndarray]
def agreement(labels, truth, k) -> float
def run_em(X, k, n_runs=20, seed=0, tol=1e-6) -> list[EMResult]
def plot(X, z, runs, kmeans_labels, path) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `sample_mixture(n, weights, means, covariances, rng=None)`

Draws `n` points from the mixture: `z ~ Multinomial(weights)`, then
`x | z = j ~ N(means[j], covariances[j])` (by each covariance's Cholesky
factor).

- **Returns:** `X` `(n, p)` and the true component `z` `(n,)`. `rng` is a
  `Generator` (default seed 0).

#### `agreement(labels, truth, k)`

The fraction of points whose predicted cluster matches the true
component, under the best one-to-one relabelling (all `k!` permutations;
`k` is small).

- **Returns:** a float in `[0, 1]`.

#### `run_em(X, k, n_runs=20, seed=0, tol=1e-6)`

Runs `mixture.gmm.em` from `n_runs` starts by
`mixture.gmm.init_params(X, k, "k-means++", rng)` (the same starts
`GaussianMixture` uses), sharing one `Generator` seeded with `seed`.

- **Returns:** the list of `EMResult`s, in run order.

#### `plot(X, z, runs, kmeans_labels, path)`

A 2 × 2 figure. (a) EM's start, (b) the converged best run, both with
ellipses and points coloured by responsibilities (a light grey cross on
each true mean); (c) k-means labels with its centroids; (d) `ℓ/n`
against iteration for every run, with the true parameters' `ℓ/n` dashed.
Saves a PNG to `path`; imports matplotlib inside the function.

#### `main(argv=None)`

Command line: `python experiments/mixture_em.py [--out PATH] [--runs N]
[--seed N]`. Draws the data, runs EM and `KMeans(n_init=10)`, prints the
true and fitted `ℓ/n`, the iteration counts and both agreements, and
writes `experiments/mixture_em.png`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_ellipse(ax, mean, cov, colour)` | Draws the 1- and 2-standard-deviation ellipses of `N(mean, cov)` from its eigendecomposition |
| `_soft_colours(resp)` | `resp @ component colours`, one RGB per point |

### Contracts

- Seeded: the same `seed` gives the same figure and table.
- Uses only `mlfs` and NumPy (matplotlib for the plot).

### Dependencies

`mlfs.mixture.gmm` (`em`, `e_step`, `init_params`), `mlfs.mixture.kmeans` (`KMeans`, for panel (c));
NumPy; matplotlib (plot only).

## Tests

`tests/test_experiment_mixture_em.py`:

1. `sample_mixture` shapes and labels; with `n = 20 000` the sample
   weights, means and covariances are within `0.02`, `0.1`, `0.15` of
   `TRUE`.
2. `agreement` is 1 for a relabelled copy of the truth and `1/k`-ish for
   random labels; `run_em` returns `n_runs` results with non-decreasing
   histories.
3. `plot` writes a non-empty PNG (skipped without matplotlib).

## Code walkthrough

`sample_mixture` draws `z` with `rng.choice(k, p=weights)` and then
`x = μ_z + L_z ε` with `L_z` the Cholesky factor of `Σ_z`, gathered per
point and applied with one `einsum`. `agreement` tries all `k!`
relabellings (six for `k = 3`). `run_em` builds each start with
`mixture.gmm.init_params(X, k, "k-means++", rng)` from one shared
`Generator` and runs `em` with `tol = 1e-6` and up to 1000 steps.

`plot` takes the run with the highest final `ℓ/n`. Panel (a) recomputes
the responsibilities at that run's starting parameters (the first entry
of its `weights_path`, `means_path`, `covariances_path`); panel (b)
uses its final `resp`. Point colours are `resp @ COLOURS`, so a point
shared half and half between two components is drawn in the mix of
their colours. `_ellipse` draws `N(μ, Σ)`'s 1- and 2-sd contours from
`eigh(Σ)`: axes `2r√λ` along the eigenvectors. Panel (c) is
`KMeans(n_init=10)` on the same points; panel (d) plots every run's
`history`. The script takes under two seconds.

### Results (seed 0)

| | `ℓ/n` | Agreement with the true components |
|---|---|---|
| True parameters | −3.733 | (by construction) |
| EM, best of 20 starts | −3.724 | 92.0% |
| k-means, `k = 3` | | 78.3% |

All 20 EM starts reach the same `ℓ/n` (−3.7238), in 19 to 61 iterations
(median 24). Seeds 1 and 2 give the same picture: EM 90 to 91%, k-means
78%.

- **EM beats the true parameters on `ℓ`.** The maximum-likelihood fit of
  600 points is by definition at least as likely as the generating
  parameters on those points; the gap (0.009 per point) is overfitting
  to the sample, small with 17 parameters and 600 points.
- **k-means cuts the long component across.** Its boundaries are
  perpendicular bisectors between centroids, so the long thin
  component's far end goes to one cluster and its middle, where it meets
  the vertical one, to another (panel (c)). EM's ellipses follow the
  elongation. The 48 points (8%) it still assigns to the wrong component
  are the ambiguous ones: their largest responsibility has median 0.69
  (42 of 48 are below 0.8), against 0.9998 for the points it gets right.
  They sit where the components overlap, and show as mixed colours in
  (b).
- The slowest runs in (d) sit on a plateau for several iterations before
  climbing: two components start sharing one cluster and need a while to
  separate, the EM version of k-means' local optimum, except that here
  every start escapes it.

### Changes from the design

- Panel (d) uses a linear iteration axis (a symlog axis left almost no
  tick labels).
