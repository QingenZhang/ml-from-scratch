# `mlfs/core/validation.py`

Status: Walkthrough done
Module: 0, shared utilities
Derivation: none (input plumbing shared by every model)

## Purpose

The input checks and the small data transforms that every model needs
and that no model owns: checking a feature matrix, checking a feature
matrix together with a real-valued target, prepending the ones column for
an intercept, and turning class labels into indices.

They used to live in model packages: `check_Xy` and `add_intercept` in
`mlfs/linear/base.py`, and `check_X` and `encode_labels` were designed
into `mlfs/glm/base.py`. That made `glm` import `linear`, and every later
module (generative classifiers, SVM, the MLP, trees, clustering) would
have had to import `glm` to encode labels. Moving them to `core` keeps
the rule that a model package imports only `core` and its own `base.py`.

Callers: `mlfs/linear/*` (now), `mlfs/glm/*` (Module 2), and every later
model; the Module 2 experiment uses `add_intercept`.

Out of scope:

- Anything model-specific. `center_data` (the closed-form linear models'
  intercept convention) and `solve_svd` stay in `mlfs/linear/base.py`;
  checks of what a valid target is for a particular model (0/1, counts,
  at least two classes) stay in that model's file.
- Sample weights, sparse matrices, pandas inputs, dtype preservation:
  everything is converted to a dense float64 array (labels excepted).

## Structures

### Notation

| Code | Notes | Meaning |
|---|---|---|
| `X` | rows `x⁽ⁱ⁾` | Features, `(n, p)` |
| `p` | `d` | Number of features |
| `add_intercept(X)` | `x₀ = 1` | The ones column, so `θ₀` is the intercept |
| `classes`, `idx` | `y ∈ {1, …, k}` | The notes number classes from 1; the code uses indices `0..K−1` into `classes` |

### Public interface

```python
def check_X(X, n_features=None) -> np.ndarray
def check_Xy(X, y) -> tuple[np.ndarray, np.ndarray]
def add_intercept(X, fit_intercept=True) -> np.ndarray
def encode_labels(y) -> tuple[np.ndarray, np.ndarray]     # classes (K,), idx (n,)
def lookup_labels(classes, y) -> np.ndarray                # idx (n,)
```

### Class and function reference

#### `check_X(X, n_features=None)`

The feature check every `fit` and every prediction method starts with.
It returns a float **copy**, so nothing downstream can modify the caller's
array.

- **Arguments:** `X`, array-like `(n, p)`; `n_features`, if given, the `p`
  the model was fitted with (prediction methods pass it).
- **Returns:** `X` as a new float64 array.
- **Raises:** `ValueError` if `X` is not 2-D, has no rows, contains NaN
  or inf, or (with `n_features`) does not have `n_features` columns. A
  matrix with zero columns is allowed (an intercept-only model).

#### `check_Xy(X, y)`

`check_X` plus the check of a **real-valued** target, for regressors.
Classifiers call `check_X` and `encode_labels` instead, because their
labels may be strings and must not be cast to float.

- **Arguments:** `X`, array-like `(n, p)`; `y`, array-like `(n,)`.
- **Returns:** `(X, y)` as new float64 arrays.
- **Raises:** everything `check_X` raises, and `ValueError` if `y` is not
  1-D, contains NaN or inf, or has a different length from `X`.

#### `add_intercept(X, fit_intercept=True)`

The notes' intercept convention: prepend a column of ones (`x₀ = 1`), so
that `θ₀` is the intercept and is fitted by the same rule as the slopes.
Used by the models that do not centre their data: `linear.lms`,
`linear.lwr` and every GLM.

- **Arguments:** `X`, `(n, p)`; `fit_intercept`, if `False` the function
  only returns a float copy.
- **Returns:** `(n, p + 1)` with the ones first, or `(n, p)`; always a new
  array.

It does not validate `X`: callers have already run `check_X` or
`check_Xy`.

#### `encode_labels(y)`

Maps arbitrary class labels to indices `0..K−1`, in sorted order, as
scikit-learn's `classes_` does. Every classifier uses it, so none has to
import another.

- **Arguments:** `y`, array-like `(n,)` of hashable, sortable labels
  (ints, strings, bools).
- **Returns:** `(classes, idx)`: the sorted unique labels `(K,)` and
  `(n,)` int indices with `classes[idx] == y`.
- **Raises:** `ValueError` if `y` is not 1-D or is empty. How many classes
  are allowed is the caller's decision (logistic regression needs exactly
  two, softmax at least two).

#### `lookup_labels(classes, y)`

The prediction-time partner of `encode_labels`: maps labels to indices
into the `classes` a model learned in `fit`, so `score` and
`log_likelihood` can encode `y` the same way. Added with Module 3 (it was
`glm.base._lookup_labels`; the generative classifiers need it too, and
model packages must not import each other).

- **Arguments:** `classes`, the sorted `(K,)` labels from
  `encode_labels`; `y`, array-like `(n,)`.
- **Returns:** `(n,)` int indices with `classes[idx] == y`.
- **Raises:** `ValueError` if `y` is not 1-D, or contains a label not in
  `classes` (the message lists the unseen labels).

#### Internal helpers

| Helper | What it does |
|---|---|
| `_check_finite(a, name)` | Raises `ValueError` naming `name` if `a` has a NaN or inf |

### Classes and data structures

None: plain functions.

### Contracts

- Every function returns new arrays; inputs are never modified.
- Floats are float64. Labels keep their own dtype in `classes`.
- Error messages name the argument and the shape or problem, so a bad
  input fails at the check rather than deep inside an SVD or a Cholesky
  factorisation ("SVD did not converge" for a NaN was the old symptom).
- This file imports only NumPy, so any `mlfs` file can import it.

### Dependencies

NumPy only. Used by `mlfs.linear` (`base`, `ols`, `lms`, `ridge`, `lwr`),
by `mlfs.glm` from Module 2, and by every later model package.

## Tests

`tests/test_validation.py`:

- `check_X` returns a float copy (changing it leaves the input alone);
  raises on 1-D input, zero rows, NaN, inf, and a wrong column count when
  `n_features` is given; accepts zero columns.
- `check_Xy` returns float copies and raises on a 1-D `X`, a 2-D `y`,
  mismatched lengths, an empty `X` and a NaN in `y`.
- `add_intercept` prepends exactly one column of ones, and without an
  intercept returns an equal copy that is not the input.
- `encode_labels` round-trips int and string labels in sorted order
  (`classes[idx] == y`), works on bools, and raises on a 2-D or empty `y`.
- `lookup_labels` inverts `encode_labels` on the training labels and on a
  subset of them, and raises on an unseen label (smaller, larger and
  in-between than every class) and on a 2-D `y`.

`tests/test_linear_base.py` adds one integration check: a Module 1 model
given NaN or empty input raises `ValueError` from the shared check, both
in `fit` and in `predict`.

## Code walkthrough

- **`_check_finite`** is `np.all(np.isfinite(a))`, one vectorised pass.
  It runs after the shape checks, so a wrong-shape input reports its shape
  rather than a NaN it happens to contain.
- **`check_X`** converts with `np.array(X, dtype=float)`, which always
  copies (unlike `np.asarray`), then checks, in order: 2-D, at least one
  row, the column count when `n_features` is given, finite. Zero columns
  pass on purpose: an intercept-only model is legitimate and
  `lasso.alpha_max` already handles `p = 0`.
- **`check_Xy`** calls `check_X`, copies `y` to float the same way, and
  checks 1-D, matching length and finiteness. The length check comes
  before the finite check so a mismatched pair gets the clearer message.
- **`add_intercept`** is `np.column_stack([np.ones(n), X])`. With
  `fit_intercept=False` it returns `np.array(X, dtype=float)`, a copy, so
  callers get a new array either way. It is unchanged from
  `linear/base.py`.
- **`encode_labels`** is `np.unique(y, return_inverse=True)`, which sorts
  the unique labels and gives each element its position among them. The
  indices are cast to `int` so their dtype is the same on every platform.

### Changes from the design

- None in behaviour. `check_Xy` and `add_intercept` came from
  `mlfs/linear/base.py`, and `check_X` and `encode_labels` from the
  Module 2 design of `mlfs/glm/base.py`. Compared with the old
  `linear.base.check_Xy`, inputs that are empty or contain NaN or inf now
  raise `ValueError` at the check instead of failing later (an empty `X`
  used to give NumPy warnings and NaN coefficients, a NaN gave "SVD did not
  converge").
- `LinearModel.predict` and LWR's `_check_query` now use `check_X` with
  `n_features`, so prediction inputs get the same checks.
