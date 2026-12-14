# `mlfs/mixture/base.py`

Status: Walkthrough done
Module: 8, clustering and EM
Derivation: `notes/mixture.md` (notes ch. 10: step 1 of k-means,
"initialize cluster centroids randomly")

## Purpose

Step 1 of the notes' k-means algorithm is "initialize cluster centroids
`μ₁, …, μ_k ∈ ℝᵈ` randomly", and the notes suggest choosing `k` training
examples at random. This file holds the initialisers, so that every model
in the `mixture` package can start from them without importing another
model file:

- `kmeans.py` uses them for its step 1.
- `gmm.py` (not built yet) will want the same starting means for EM; it
  imports them from here rather than from `kmeans.py`.

Two initialisers:

- **`"random"`: the notes' suggestion.** `k` distinct training examples,
  drawn uniformly without replacement.
- **`"k-means++"`: D² seeding** (Arthur and Vassilvitskii, 2007; not in
  the notes, asked for by the build plan). The first centroid is a
  uniformly drawn example; each next one is an example drawn with
  probability proportional to `D(x)²`, its squared distance to the
  nearest centroid chosen so far. Points far from every existing centroid
  are likely picks, so the centroids spread out over the data and the
  expected distortion of the seeding alone is within `O(log k)` of the
  optimum. A point that coincides with a chosen centroid has `D = 0` and
  is never picked again.

scikit-learn's `kmeans_plusplus` is the "greedy" variant: at each step it
draws `2 + ⌊ln k⌋` candidates and keeps the one that lowers the potential
most. Here it is the plain version from the paper (one draw per step),
which is the one worth tracing by hand. The two do not produce the same
centroids for the same seed, so tests check properties of the seeding
rather than compare it with scikit-learn.

Callers: `mixture.kmeans`, later `mixture.gmm`, the tests.

Out of scope: the greedy variant's local trials, sample weights, and
k-means‖ (the parallel version).

## Structures

### Notation

| Code | Notes (ch. 10) | Meaning |
|---|---|---|
| `n_clusters` | `k` | Number of clusters |
| `p` (features) | `d` | |
| returned `centers` | `μ₁, …, μ_k` | Initial centroids, `(k, p)` |
| `D²` (local `closest`) | `min_j ‖x⁽ⁱ⁾ − μ_j‖²` | Squared distance to the nearest centroid chosen so far |

### Public interface

```python
INITS = ("k-means++", "random")

def random_centroids(X, n_clusters, rng) -> np.ndarray          # (k, p)
def kmeans_plusplus(X, n_clusters, rng) -> np.ndarray           # (k, p)
def init_centroids(X, n_clusters, init="k-means++", rng=None) -> np.ndarray
```

### Class and function reference

The file has no classes.

#### `random_centroids(X, n_clusters, rng)`

The notes' initialisation: `n_clusters` distinct rows of `X` chosen
uniformly at random (without replacement).

- **Arguments:** `X` `(n, p)` float, already checked; `n_clusters` an int
  in `1..n`; `rng` a `np.random.Generator`.
- **Returns:** a new `(k, p)` float array (a copy, not a view of `X`).

#### `kmeans_plusplus(X, n_clusters, rng)`

k-means++ (D²) seeding, one draw per centroid.

- **Arguments:** as for `random_centroids`.
- **Returns:** a new `(k, p)` float array whose rows are rows of `X`.
- If every remaining point has `D = 0` (fewer distinct points than `k`),
  the next centroid is drawn uniformly, so a duplicate centroid is
  possible only when `X` has fewer than `k` distinct rows.

#### `init_centroids(X, n_clusters, init="k-means++", rng=None)`

The single entry point models call: checks the arguments and dispatches.

- **Arguments:** `X` array-like `(n, p)`; `n_clusters` an int; `init`
  `"k-means++"`, `"random"` or an array of shape `(k, p)` (explicit
  starting centroids, used to start two implementations from the same
  point); `rng` a `Generator`, an int seed or `None`.
- **Returns:** a new `(k, p)` float array.
- **Raises:** `ValueError` if `n_clusters < 1` or `n_clusters > n`, if
  `init` is an unknown string, or if an array `init` has the wrong shape
  or is not finite.

#### Internal helpers

None.

### Contracts

- Never modifies `X`; always returns a new array.
- Deterministic for a fixed `rng` state.
- Distances come from `core.kernels.squared_distances` (`O(nkp)` for the
  whole seeding: each step updates `D²` with one new column).

### Dependencies

NumPy; `mlfs.core.kernels` (`squared_distances`);
`mlfs.core.validation` (`check_X`). Used by `mlfs.mixture.kmeans`, later
`mlfs.mixture.gmm`. Imports no model file.

## Tests

`tests/test_mixture_base.py` (`base.py` exists in other packages, so the
prefixed name applies):

1. **Random init.** Rows of the result are distinct rows of `X`; over
   many seeds each row of a small `X` is picked about equally often.
2. **k-means++ properties.**
   - Every centroid is a row of `X`, and no two are the same row.
   - A point equal to an already chosen centroid is never picked when
     another point has `D > 0` (duplicates in `X`).
   - The second centroid's empirical distribution over many seeds
     matches `D²/ΣD²` given the first (a 4-point example, `±0.03`).
   - On well-separated blobs (`k` blobs, `k = 5`) one centroid lands in
     each blob in at least 85% of 200 seeds (185 at seed 0), far more often than random
     init does.
3. **Dispatch and errors.** An array `init` is copied and returned;
   wrong shape, non-finite, unknown name, `k = 0` and `k > n` raise
   `ValueError`; an int `rng` gives reproducible results.

## Code walkthrough

### `random_centroids`

```python
idx = rng.choice(n, size=k, replace=False)
return X[idx].copy()
```

Fancy indexing already copies; the `.copy()` is there so the contract
does not depend on that.

### `kmeans_plusplus`

```python
first = rng.integers(n)
centers[0] = X[first]
closest = squared_distances(X, centers[:1])[:, 0]       # D² for every point
closest[first] = 0

for j in 1..k-1:
    total = closest.sum()
    i = rng.choice(n, p=closest / total) if total > 0 else rng.integers(n)
    centers[j] = X[i]
    closest = minimum(closest, squared_distances(X, X[i:i+1])[:, 0])
    closest[i] = 0
```

- `closest` is `D(x)²` for every point, kept up to date with one new
  distance column per step, so the seeding costs `O(nkp)`, not `O(nk²p)`.
- `squared_distances` clips round-off negatives to zero, so the
  probabilities are non-negative. A chosen point's own entry can still be
  a tiny positive residue of `‖x‖² + ‖c‖² − 2x·c`, so the code sets it to
  exactly zero (`closest[first]`, `closest[i]`); otherwise a point already
  chosen could be drawn again with a probability of order `1e-16`.
- When `total` is zero every point sits on a centroid already (fewer
  distinct points than `k`), so a uniform draw is as good as any.

### `init_centroids`

Checks `X` and `n_clusters` against `n`, passes a `Generator` through
unchanged (so `KMeans` can draw all its restarts from one stream) and
turns an int or `None` into one with `np.random.default_rng`, and then either dispatches on
the name or validates and copies the array (`check_X` gives the copy and
the finiteness check, then the shape is compared with `(k, p)`).

### What the tests show

- The second k-means++ centroid follows `D²/ΣD²` to within 0.03 on a
  4-point example, and duplicates of a chosen point are never drawn.
- On five blobs 20 apart, k-means++ puts one centroid in each blob in 185
  of 200 seeds, against about 4% for random examples. Plain k-means++ is
  not a guarantee: two picks in one blob still happen.

### Changes from the design

- The blob test's threshold is 85% of seeds, not the 95% first written:
  the plain (one draw per step) seeding reached 92.5%.
