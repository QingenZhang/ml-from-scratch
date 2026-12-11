# `mlfs/core/splits.py`

Status: Design
Module: 0, shared utilities
Used by: every module's experiments (held-out error, learning curves),
module 1 (choosing the ridge and lasso penalty), module 6 (comparing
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

*Added after implementation.*
