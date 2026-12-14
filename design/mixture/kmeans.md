# `mlfs/mixture/kmeans.py`

Status: Walkthrough done
Module: 8, clustering and EM
Derivation: `notes/mixture.md` (notes ch. 10: the k-means algorithm and
the distortion function `J(c, μ)`)

## Purpose

The notes' k-means clustering (ch. 10), Lloyd's algorithm: given unlabeled
`x⁽¹⁾, …, x⁽ⁿ⁾ ∈ ℝᵈ` and `k`, find centroids `μ₁, …, μ_k` and
assignments `c⁽ⁱ⁾ ∈ {1..k}` that make the **distortion**

```
J(c, μ) = Σᵢ ‖x⁽ⁱ⁾ − μ_{c⁽ⁱ⁾}‖²
```

small. The notes' algorithm:

1. Initialise the centroids (here by `mixture.base.init_centroids`:
   k-means++ by default, or the notes' `k` random examples).
2. Repeat until convergence:
   - **assign:** `c⁽ⁱ⁾ := argmin_j ‖x⁽ⁱ⁾ − μ_j‖²` for every `i`;
   - **update:** `μ_j := Σᵢ 1{c⁽ⁱ⁾ = j} x⁽ⁱ⁾ / Σᵢ 1{c⁽ⁱ⁾ = j}` for every `j`.

The notes' convergence argument is that k-means is **coordinate descent on
`J`**: the assign step minimises `J` over `c` with `μ` fixed, the update
step minimises it over `μ` with `c` fixed. So `J` never increases, which is
the invariant the build plan asks the tests to check, and the code records
`J` after every iteration so the tests (and the experiment) can see it.

`J` is not convex, so the result depends on the start (the notes: "k-means
can be susceptible to local optima"). The notes' remedy, run several times
from different random starts and keep the lowest `J`, is `n_init`.

Two choices the notes leave open:

- **Empty clusters.** If no point is assigned to `μ_j`, the update's
  denominator is zero. The code then moves `μ_j` onto the point farthest
  from its own (newly updated) centroid, as scikit-learn does. This keeps
  coordinate descent's guarantee: with `c` fixed, an empty centroid adds
  nothing to `J`, so placing it anywhere leaves `J` unchanged, and the next
  assign step can only lower `J` (that point now has distance 0).
- **When to stop.** When the assign step changes no `c⁽ⁱ⁾` (then the
  update changes no `μ_j`, a fixed point), or when the centroids moved by
  less than `tol` in squared Frobenius norm, scaled by the data's mean
  per-feature variance (scikit-learn's rule, so `tol` means the same on
  both sides), or after `max_iter` iterations.

Callers: the tests, both Module 8 experiments (`mixture_em` uses
`KMeans` as the hard-clustering comparison), users. `gmm.py` does not
import this file; shared pieces live in `mixture/base.py`.

Out of scope: sample weights, Elkan's triangle-inequality acceleration,
mini-batch k-means, choosing `k`, and k-medoids.

## Structures

### Notation

| Code | Notes (ch. 10) | Meaning |
|---|---|---|
| `n_clusters` | `k` | Number of clusters |
| `p` (features) | `d` | |
| `cluster_centers_` | `μ₁, …, μ_k` | Centroids, `(k, p)`, row `j` is `μ_{j+1}` |
| `labels_` | `c⁽¹⁾, …, c⁽ⁿ⁾` | Assignments, `0..k−1` (the notes count from 1) |
| `inertia_` | `J(c, μ)` | Distortion at the returned `c`, `μ` (a sum, not an average) |
| `inertia_history_` | `J` after each iteration | Non-increasing |
| `distortion(X, centers, labels)` | `J(c, μ)` | |
| `n_init` | "run k-means many times" | Keep the run with the lowest `J` |
| `score(X)` | `−J` | scikit-learn's sign convention |

### Public interface

```python
@dataclass(frozen=True)
class LloydResult:
    centers: np.ndarray        # (k, p)
    labels: np.ndarray         # (n,) int
    inertia: float
    history: np.ndarray        # (n_iter + 1,)
    center_path: np.ndarray    # (n_iter + 1, k, p)
    n_iter: int
    converged: bool

def distortion(X, centers, labels) -> float
def assign(X, centers) -> tuple[np.ndarray, np.ndarray]     # labels (n,), squared distances (n,)
def lloyd(X, centers, max_iter=300, tol=1e-4) -> LloydResult

class KMeans:
    def __init__(self, n_clusters=8, init="k-means++", n_init=10,
                 max_iter=300, tol=1e-4, seed=None): ...
    def fit(self, X) -> "KMeans": ...
    def fit_predict(self, X) -> np.ndarray: ...     # (n,)
    def predict(self, X) -> np.ndarray: ...         # (m,)
    def transform(self, X) -> np.ndarray: ...       # (m, k)
    def score(self, X) -> float: ...                # −J
```

### Class and function reference

#### `distortion(X, centers, labels)`

The notes' distortion function `J(c, μ) = Σᵢ ‖x⁽ⁱ⁾ − μ_{c⁽ⁱ⁾}‖²`.

- **Arguments:** `X` `(n, p)`, `centers` `(k, p)`, `labels` `(n,)` ints
  in `0..k−1`.
- **Returns:** a float, computed from the differences `x⁽ⁱ⁾ − μ_{c⁽ⁱ⁾}`
  directly (not from the `‖x‖² + ‖μ‖² − 2x·μ` expansion), so it carries
  no cancellation error and the monotonicity tests are exact up to
  ordinary round-off.

#### `assign(X, centers)`

The assign step: for each row, the index of the nearest centroid and the
squared distance to it.

- **Arguments:** `X` `(n, p)`, `centers` `(k, p)`.
- **Returns:** `labels` `(n,)` int and `d2` `(n,)` float. Ties go to the
  lowest index (`argmin`).

#### `LloydResult` (dataclass)

The outcome of one run of Lloyd's algorithm from one start: what `lloyd`
returns and what `KMeans` keeps from its best run. Fields are listed in
the interface above and in the field table below.

#### `lloyd(X, centers, max_iter=300, tol=1e-4)`

One run of the notes' algorithm from the given starting centroids
(step 2, with step 1 already done).

- **Arguments:** `X` `(n, p)` float (already checked), `centers` `(k, p)`
  starting centroids (not modified), `max_iter` the most update+assign
  rounds, `tol ≥ 0` the relative tolerance on the centroid shift
  (`tol = 0`: stop only when no assignment changes).
- **Returns:** a `LloydResult`. `history[0]` is `J` with the points
  assigned to the starting centroids; `history[t]` is `J` after the
  `t`-th update and assign. `center_path[t]` are the centroids that
  `history[t]` is measured at. `converged` is `True` if it stopped before
  `max_iter` (no change in assignments, or shift below `tol`).

#### `KMeans` (class)

k-means clustering with `n_init` restarts. Use it to find `k` compact
clusters when distances in the raw feature space are meaningful (scale
the features first otherwise).

- `__init__(n_clusters=8, init="k-means++", n_init=10, max_iter=300,
  tol=1e-4, seed=None)`: `init` is `"k-means++"`, `"random"` or a
  `(k, p)` array; with an array, `n_init` is ignored (one run, as in
  scikit-learn). `seed` is an int or `None` and drives every
  restart's initialisation. Raises `ValueError` for `n_clusters < 1`,
  `n_init < 1`, `max_iter < 1`, `tol < 0` or an unknown `init` name.
- `fit(X)`: checks `X` (`core.validation.check_X`), runs `lloyd` from
  `n_init` starts and keeps the run with the lowest `J` (the first on a
  tie). Stores `cluster_centers_`, `labels_`, `inertia_`,
  `inertia_history_`, `n_iter_`, `converged_` from that run,
  `run_inertias_` (the final `J` of every run, `(n_init,)`) and
  `n_features_in_`. Raises `ValueError` if `n_clusters > n`. Returns
  `self`.
- `fit_predict(X)`: `fit(X).labels_`.
- `predict(X)`: the nearest centroid's index for each row, `(m,)`.
- `transform(X)`: Euclidean distances to every centroid, `(m, k)` (as
  scikit-learn; square them to get the terms of `J`).
- `score(X)`: `−J` of `X` assigned to the fitted centroids (higher is
  better, as in scikit-learn).

#### Internal helpers

| Helper | What it does |
|---|---|
| `_update(X, labels, k)` | The update step: per-cluster means via `np.add.at`; any empty cluster moves onto the point with the largest distance to its own new centroid |
| `KMeans._check_fitted()` | `RuntimeError` before `fit` |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `cluster_centers_` | `(k, p)` float | `μ` |
| `labels_` | `(n,)` int | `c` for the training data, consistent with `cluster_centers_` (each point's nearest centroid) |
| `inertia_` | float | `J(labels_, cluster_centers_)` |
| `inertia_history_` | `(n_iter_ + 1,)` float | `J` per iteration of the best run, non-increasing |
| `n_iter_`, `converged_` | int, bool | Of the best run |
| `run_inertias_` | `(n_init,)` float | Final `J` of each run, to see the local optima |
| `n_features_in_` | int | `p` |

### Contracts

- `inertia_` is a sum over examples, like the notes' `J` and
  scikit-learn's `inertia_`, not an average.
- The returned labels are always the nearest-centroid assignment for the
  returned centroids (the run ends on an assign step), so `predict` on the
  training data returns `labels_`.
- From the same explicit `init` array, with `n_init = 1` and `tol = 0`,
  `fit` reaches the same centroids, labels and inertia as scikit-learn's
  `KMeans(algorithm="lloyd")` whenever no cluster empties (scikit-learn's
  empty-cluster rule is the same idea but not guaranteed to pick the same
  point).
- `X` is copied and never modified; an `init` array is copied.

### Dependencies

NumPy; `mlfs.mixture.base` (`init_centroids`); `mlfs.core.kernels`
(`squared_distances`); `mlfs.core.validation` (`check_X`). Imports no
other model file.

## Tests

`tests/test_kmeans.py`, mainly on 2-d Gaussian blobs (`k = 4`, `n = 400`)
and a 5-feature set with overlapping clusters.

1. **Agreement with scikit-learn.** From the same explicit start
   (`n_init = 1`, `tol = 0`), `cluster_centers_` and `inertia_` match
   `sklearn.cluster.KMeans(algorithm="lloyd")` to `1e-8` relative and
   `labels_` match exactly, on both data sets and for several starts
   (k-means++ starts from `mixture.base`, and the notes' random-example
   starts). With the default `tol` the inertia still matches to `1e-6`.
2. **Coordinate descent (notes ch. 10).**
   - `inertia_history_` never increases (to `1e-9` relative), on clean
     and on overlapping data and from random starts.
   - Each half-step separately does not increase `J`: `assign` with `μ`
     fixed and `_update` with `c` fixed, checked over a run.
   - At convergence, each centroid is the mean of its points and each
     point is nearest its own centroid.
3. **Restarts.** With `n_init = 10`, `inertia_` equals the minimum of
   `run_inertias_` and is no larger than any single-run fit from the same
   seed's first start.
4. **Empty clusters.** A start with a centroid far from all data (so its
   cluster is empty) still ends with `k` non-empty clusters and a
   non-increasing history.
5. **Behaviour.** `predict(X_train)` equals `labels_`; `transform` has
   shape `(m, k)` and its squared row minimum summed is `−score(X)`;
   `distortion` equals `inertia_`; well-separated blobs are recovered
   exactly (up to a relabelling); invalid arguments, `k > n` and
   `predict` before `fit` raise; inputs are not modified; the same `seed`
   gives the same result.

## Code walkthrough

Read it in the order of the notes' algorithm: `assign`, `_update`, then
`lloyd` that alternates them, then `KMeans` that restarts `lloyd`.

### `distortion(X, centers, labels)`

```python
diff = X - centers[labels]          # x⁽ⁱ⁾ − μ_{c⁽ⁱ⁾}, (n, p)
return einsum("ij,ij->", diff, diff)
```

`centers[labels]` gathers each point's own centroid, so this is the notes'
`J` line for line. It is computed from the differences rather than from
the `‖x‖² + ‖μ‖² − 2x·μ` expansion that `assign` uses, because the
expansion loses digits when `‖x‖` is large next to `‖x − μ‖`, and the
monotonicity tests compare consecutive values of `J`.

### `assign(X, centers)`: minimise `J` over `c`

```python
D = squared_distances(X, centers)   # (n, k), ‖x⁽ⁱ⁾ − μ_j‖²
labels = argmin(D, axis=1)          # c⁽ⁱ⁾ := argmin_j
```

One `(n, k)` matrix from `core.kernels.squared_distances` (the expansion,
one matrix product, `O(nkp)`), then a row-wise `argmin`, which breaks ties
towards the lower index. It also returns the chosen distances, which
nothing in the loop needs but callers find handy.

### `_update(X, labels, k)`: minimise `J` over `μ`

```python
counts = bincount(labels, minlength=k)      # Σᵢ 1{c⁽ⁱ⁾ = j}
add.at(sums, labels, X)                     # Σᵢ 1{c⁽ⁱ⁾ = j} x⁽ⁱ⁾
centers[nonempty] = sums / counts           # the notes' μ_j
```

`np.add.at` is the unbuffered scatter-add: `sums[labels] += X` would add
only one row per cluster when a label repeats. Clusters with no points
keep no mean; each one is moved onto one of the points farthest from
their own new centroid (largest `‖x⁽ⁱ⁾ − μ_{c⁽ⁱ⁾}‖²` first, a stable sort
so ties are deterministic). As the Purpose explains, this never raises
`J`: the empty centroid has no points yet, and the next `assign` gives it
at least the point it sits on.

### `lloyd(X, centers, max_iter, tol)`

```python
labels = assign(X, centers)                       # c⁽⁰⁾ for μ⁽⁰⁾
history = [J(c⁽⁰⁾, μ⁽⁰⁾)]
repeat max_iter times:
    new_centers = _update(X, labels, k)           # μ⁽ᵗ⁺¹⁾ from c⁽ᵗ⁾
    new_labels  = assign(X, new_centers)          # c⁽ᵗ⁺¹⁾ from μ⁽ᵗ⁺¹⁾
    shift = ‖μ⁽ᵗ⁺¹⁾ − μ⁽ᵗ⁾‖²_F
    history.append(J(c⁽ᵗ⁺¹⁾, μ⁽ᵗ⁺¹⁾))
    stop if c⁽ᵗ⁺¹⁾ == c⁽ᵗ⁾ or shift ≤ tol · mean(var(X))
```

- One iteration is "update, then assign", the reverse of the notes'
  order inside the loop. The first assign is done before the loop, so the
  sequence of steps is the notes' exactly, and every recorded `J` is at a
  pair `(c, μ)` where `c` is the nearest-centroid assignment for `μ`. That
  is what `labels_` and `inertia_` mean, so the run ends consistent
  without the extra assign step scikit-learn does after a `tol` stop.
- If the assignment did not change, the next update would reproduce
  `μ⁽ᵗ⁺¹⁾`: a fixed point of both coordinate steps, so it stops. With
  `tol = 0` the other test only fires when the centroids did not move at
  all, which is a fixed point too.
- The tolerance is scaled by `mean(var(X, axis=0))`, as in
  scikit-learn, so it is relative to the spread of the data.
- `center_path` copies the centroids at each step (`(n_iter + 1)·k·p`
  floats), cheap at this scale and what the experiment draws.

Counting iterations differs from scikit-learn by one in either direction
(it counts assign-then-update rounds and checks the labels one step
later), so the tests compare results, not `n_iter_`.

### `KMeans.fit`

```python
rng = default_rng(seed)
for run in range(n_init):                        # 1 when init is an array
    start = init_centroids(X, k, init, rng)      # mixture.base
    result = lloyd(X, start, max_iter, tol)
    keep result if result.inertia < best.inertia # first wins a tie
```

One `Generator` feeds every restart, so `n_init = 1` with a seed gives
exactly the first of the `n_init = 10` runs with that seed (a test relies
on it). `run_inertias_` keeps every run's final `J`, which is how the
local optima in the notes become visible.

### `predict`, `transform`, `score`

`predict` is `assign` against the fitted centroids. `transform` is the
square root of `squared_distances` (Euclidean, as in scikit-learn).
`score` assigns and returns `−distortion`, so on the training data it is
exactly `−inertia_`.

### What the tests show

- From the same start (k-means++ and random-example starts, three seeds,
  blobs and overlapping 5-d data), centroids match scikit-learn's Lloyd to
  `1e-8`, labels exactly, inertia to `1e-8`; with the default `tol` the
  inertia agrees to `1e-6`.
- `J` never increases, run by run and half-step by half-step, and at
  convergence each centroid is the mean of its points.
- A centroid placed at (1000, 1000), whose cluster is empty from the
  start, is relocated, and the run still ends with four non-empty
  clusters and a non-increasing `J`.

### Changes from the design

- `_update` takes `(X, labels, k)`; the `d2` argument in the first draft
  was not needed, since the empty-cluster rule measures distances to the
  new centroids, which `_update` computes itself.
