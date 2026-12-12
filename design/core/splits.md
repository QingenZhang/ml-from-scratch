# `mlfs/core/splits.py`

Status: Walkthrough done
Module: 0, shared utilities
Used by: every module's experiments (held-out error, learning curves),
module 1 (choosing the ridge and lasso penalty), module 7 (comparing
out-of-bag error with held-out error)

## Purpose

Split data for honest evaluation: one random train/test split, k-fold
cross-validation indices, and a helper that runs a model through every fold
and returns the scores.

Out of scope: stratified and grouped splits, time-series splits, repeated
k-fold, nested CV and a grid-search object. A penalty sweep is a short loop
over `cross_val_score`.

## Structures

### Public interface

```python
def train_test_split(*arrays, test_size=0.25, shuffle=True, seed=0) -> list

class KFold:
    def __init__(self, n_splits=5, shuffle=False, seed=None): ...
    def split(self, X) -> Iterator[tuple[np.ndarray, np.ndarray]]: ...

def cross_val_score(model, X, y, metric, n_splits=5, shuffle=True, seed=0,
                    method="predict") -> np.ndarray
```

### Class and function reference

#### `train_test_split(*arrays, test_size=0.25, shuffle=True, seed=0)`

Makes one random hold-out split, applying the same row permutation to every
array so rows stay paired. For a quick held-out score.

- **Arguments:** `arrays`, one or more arrays with the same number of rows
  (usually `X, y`); `test_size`, a fraction in (0, 1) or an integer number
  of test rows; `shuffle`, whether to permute before splitting; `seed`, for
  reproducibility.
- **Returns:** a list `[a_train, a_test, b_train, b_test, ...]`.
- **Raises:** `ValueError` for different-length arrays, a bad `test_size`,
  or a split that leaves either side empty.

#### `KFold` (class)

A k-fold cross-validation splitter: cuts the rows into `n_splits` folds of
near-equal size and, for each fold, gives the indices to train on (all the
other folds) and to test on (that fold). Fields are listed in the table
below.

- `__init__(n_splits=5, shuffle=False, seed=None)`: raises `ValueError` if
  `n_splits` is not an integer ≥ 2.
- `split(X)`: a generator yielding `(train_idx, test_idx)` integer arrays,
  one pair per fold. Only `len(X)` is used. Raises `ValueError` if there
  are fewer rows than folds.
- `__repr__()`: shows the settings.

#### `cross_val_score(model, X, y, metric, n_splits=5, shuffle=True, seed=0, method="predict")`

Runs k-fold cross-validation: for each fold, fits a fresh copy of `model`
on the training rows and scores its predictions on the held-out rows. For
choosing hyperparameters and estimating generalisation error.

- **Arguments:** `model`, any object with `fit(X, y)` and the prediction
  method named by `method`; `X`, `y`, the data; `metric`, a function
  `metric(y_true, prediction) -> float` such as `r2_score`; `n_splits`,
  `shuffle`, `seed`, passed to `KFold`; `method`, `"predict"` or
  `"predict_proba"`.
- **Returns:** a float array with one score per fold.
- **Raises:** `ValueError` for different-length `X` and `y` or a bad
  `n_splits`. The caller's `model` is never fitted.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_n_samples(arrays)` | Returns the shared length of the arrays, or raises `ValueError` if there are none or their lengths differ |

### `KFold`

| Field | Type | Meaning |
|---|---|---|
| `n_splits` | `int` | Number of folds, at least 2 |
| `shuffle` | `bool` | Shuffle the row order once before cutting folds |
| `seed` | `int` or `None` | Seed for that shuffle |

`split(X)` yields `(train_idx, test_idx)` integer index arrays. Only
`len(X)` is used. The test folds are disjoint and together cover every row
exactly once. Fold sizes differ by at most one: the first `n % n_splits`
folds get one extra row, which is scikit-learn's rule, so with
`shuffle=False` the folds are identical to `sklearn.model_selection.KFold`.
Calling `split` twice with the same seed gives the same folds.

### Contracts

- **`train_test_split`** takes any number of arrays with the same first
  dimension and returns `[a_train, a_test, b_train, b_test, ...]`, the same
  order as scikit-learn. `test_size` is a fraction in (0, 1), giving
  `ceil(test_size * n)` test rows, or an integer count. Both sides must end
  up non-empty, otherwise `ValueError`. Arrays of different lengths raise
  `ValueError`. Results are fancy-indexed copies; inputs are not modified.
- **`cross_val_score`** deep-copies `model` before each fold, so the caller's
  model is never fitted and no state leaks between folds. For each fold it
  calls `fit(X_train, y_train)`, then `getattr(model, method)(X_test)`, and
  scores with `metric(y_test, prediction)`. Use `method="predict_proba"`
  with `log_loss`. Returns one score per fold as a float array.
- `n_splits` must be at least 2 and at most `n`, otherwise `ValueError`.
- Randomness comes from `np.random.default_rng(seed)`, so a fixed seed gives
  a reproducible split.

### Dependencies

NumPy and the standard library's `copy`. No other `mlfs` module is
imported; metrics are passed in.

## Tests

`tests/test_splits.py`: `train_test_split` returns the right sizes, keeps
rows of `X` and `y` paired, partitions the rows, is reproducible with a
seed, accepts an integer `test_size`, and rejects mismatched lengths and
empty sides. `KFold` test folds partition the rows, sizes differ by at most
one, folds match scikit-learn's exactly without shuffling, and shuffling is
reproducible. `cross_val_score` agrees with
`sklearn.model_selection.cross_val_score` for `LinearRegression` on the same
unshuffled folds, does not fit the caller's model, and supports
`method="predict_proba"`.

## Code walkthrough

### `_n_samples`

Collects `len(a)` for every array into a set. One element means they agree;
more than one raises `ValueError` listing the lengths. Every public function
calls it first, so a mismatched `X` and `y` fail before any indexing.

### `train_test_split`

```python
order = rng.permutation(n) if shuffle else np.arange(n)
test_idx, train_idx = order[:n_test], order[n_test:]
for a in arrays:
    out += [a[train_idx], a[test_idx]]
```

- **One permutation, applied to every array.** Shuffling each array
  separately would break the pairing between rows of `X` and entries of `y`.
  Drawing one permutation of the row indices and indexing every array with
  it keeps them aligned.
- **Test size.** A fraction gives `ceil(test_size · n)` test rows, the same
  rounding as scikit-learn (rounding up so a small test set is never empty).
  An integer is taken as a count. The `isinstance` check runs first because
  `0 < 3 < 1` is false, so an integer would otherwise be rejected as a bad
  fraction. Either way, both sides must be non-empty.
- `np.random.default_rng(seed)` is a fresh generator per call, so the same
  seed always gives the same split and nothing depends on global state.
- Fancy indexing (`a[idx]` with an index array) returns a copy, so the
  outputs never alias the inputs.

### `KFold.split`

```python
sizes = np.full(k, n // k)
sizes[: n % k] += 1
for size in sizes:
    test_idx  = order[start:start + size]
    train_idx = np.concatenate([order[:start], order[start + size:]])
```

- **Fold sizes.** `n = q·k + r` with `0 ≤ r < k`. Every fold gets `q` rows
  and the first `r` get one more, so sizes differ by at most one and sum to
  `n`. This is exactly scikit-learn's rule, which is why unshuffled folds
  are identical to its `KFold` (and tested to be).
- **Contiguous blocks of a permutation.** The test folds are consecutive
  slices of `order`, so they are disjoint and cover every row once by
  construction. The training set is everything outside the slice.
- `split` is a generator (`yield`), so folds are produced lazily, and the
  generator is re-created on each call: calling `split` twice with the same
  seed gives the same folds.
- Only `len(X)` is read. The indices are returned rather than the data, so
  the same folds can index `X`, `y` and anything else row-aligned.

### `cross_val_score`

```python
fold_model = copy.deepcopy(model)
fold_model.fit(X[train_idx], y[train_idx])
prediction = getattr(fold_model, method)(X[test_idx])
scores.append(metric(y[test_idx], prediction))
```

- **`deepcopy` per fold.** Models store fitted state on `self` (weights,
  loss history). Fitting the same object five times would at best overwrite
  it and at worst leak state if a model warm-starts from its previous fit.
  A deep copy of the *unfitted* model gives each fold a clean start, and the
  caller's model is never touched.
- **Duck typing.** Any object with `fit` and the named prediction method
  works, which includes scikit-learn estimators (used in the tests) and the
  `mlfs` models to come. `getattr(fold_model, method)` looks up the method by
  name, so `method="predict_proba"` pairs with `metrics.log_loss`.
- The metric is passed in rather than imported, which keeps `splits` free of
  a dependency on `metrics` and lets callers pass a `lambda` or a custom
  score.
- Shuffling is on by default here (unlike `KFold`), because cross-validation
  on data sorted by target or time would otherwise give misleading folds.

### Changes from the design

None.
