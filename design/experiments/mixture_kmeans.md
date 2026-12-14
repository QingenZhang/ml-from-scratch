# `experiments/mixture_kmeans.py`

Status: Design
Module: 8, clustering and EM (the module's experiment, step 5, k-means
part; the EM figure comes with `gmm.py`)
Derivation: notes ch. 10 (k-means as coordinate descent on `J`; local
optima and restarts)

## Purpose

Produce Module 8's k-means figure. It shows the two claims of notes
ch. 10 on one data set:

1. **`J` never increases.** Every run's distortion falls monotonically and
   flattens out in a handful of iterations.
2. **`J` is not convex, so runs end in different local optima**, and the
   start matters. The figure compares the notes' start (`k` random
   training examples) with k-means++ seeding over many seeds.

Data: nine 2-d Gaussian blobs on a 3 × 3 grid (spacing 4, standard
deviation 0.6, 60 points each), clustered with `k = 9`. The right answer
is obvious to the eye, yet random starts often put two centroids in one
blob and one centroid between two blobs, a local optimum that Lloyd's
algorithm cannot leave.

Three panels:

- **(a) One run, traced.** The points coloured by final cluster, and each
  centroid's path from its start (open circle) to its end (cross), for a
  run from a random start that ends in a local optimum, so the picture
  shows the coordinate-descent steps and what gets stuck.
- **(b) `J` against iteration** for every run (thin lines), coloured by
  start, on a log `y` axis. All lines are non-increasing.
- **(c) Final `J` of every run** as a strip plot per start, with the best
  `J` found dashed. The titles give the fraction of runs within 0.1% of
  the best.

**What to predict before running.** Roughly what fraction of random
starts find the nine blobs? Does k-means++ always find them? Which start
needs more iterations?

Out of scope: choosing `k` (an elbow plot), EM and the GMM, other data.

## Structures

### Notation

| Code | Notes (ch. 10) | Meaning |
|---|---|---|
| `k` | `k` | Number of clusters (9) |
| `history` | `J(c, μ)` per iteration | From `mixture.kmeans.lloyd` |
| `center_path` | `μ` per iteration | Centroid trajectories in panel (a) |

### Public interface

```python
INITS = ("random", "k-means++")
def blob_grid(n_per=60, side=3, spacing=4.0, std=0.6, rng=None) -> tuple[np.ndarray, np.ndarray]
def run_many(X, k, init, n_runs=100, seed=0) -> list[LloydResult]
def plot(X, runs, path, traced=None) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `blob_grid(n_per=60, side=3, spacing=4.0, std=0.6, rng=None)`

Draws `side²` isotropic Gaussian blobs centred on a `side × side` grid
with the given spacing, `n_per` points each.

- **Returns:** `X` `(side²·n_per, 2)` and the true blob index `y`
  `(side²·n_per,)`, used only by the tests. `rng` is a `Generator`
  (default seed 0).

#### `run_many(X, k, init, n_runs=100, seed=0)`

Runs `mixture.kmeans.lloyd` from `n_runs` starts drawn by
`mixture.base.init_centroids(X, k, init, rng)`, one `Generator` seeded
with `seed` for all of them, `tol = 0` (run to a fixed point).

- **Returns:** the list of `LloydResult`s, in run order.

#### `plot(X, runs, path, traced=None)`

The three panels above. `runs` maps each name in `INITS` to its list of
results; `traced` is the result drawn in panel (a) (default: the first
random-start run whose final `J` is more than 1% above the best, or the
first run if none is). Saves a PNG to `path`; imports matplotlib inside
the function.

#### `main(argv=None)`

Command line: `python experiments/mixture_kmeans.py [--out PATH]
[--runs N] [--seed N]`. Prints, per start, the fraction of runs within
0.1% of the best `J`, the median iterations and the worst `J`, and
writes `experiments/mixture_kmeans.png`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_summary(runs, best)` | Fraction of runs within 0.1% of `best`, median `n_iter`, worst final `J` |

### Contracts

- Seeded: the same `seed` gives the same figure and table.
- Uses only `mlfs` and NumPy (matplotlib for the plot).

### Dependencies

`mlfs.mixture.kmeans` (`lloyd`), `mlfs.mixture.base` (`init_centroids`);
NumPy; matplotlib (plot only).

## Tests

`tests/test_experiment_mixture_kmeans.py`:

1. `blob_grid` shapes, `side²` distinct labels, and blob means within
   `0.3` of the grid points.
2. `run_many` returns `n_runs` results; every history is non-increasing;
   k-means++ reaches the best `J` in at least as many runs as random
   starts (small `n_runs = 20`).
3. `plot` writes a non-empty PNG (skipped without matplotlib).

## Code walkthrough

*Added after implementation.*
