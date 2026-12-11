# `mlfs/core/metrics.py`

Status: Walkthrough done
Module: 0, shared utilities
Used by: every module's tests and experiments; `splits.cross_val_score`

## Purpose

The scores used to compare a model with scikit-learn and to plot learning
curves: accuracy and log-loss for classifiers, mean squared error and R² for
regressors. Each is a plain function of `(y_true, y_pred)` so it can be
passed to `cross_val_score` as the `metric` argument.

Out of scope: sample weights, multi-output targets, precision/recall/F1,
ROC curves and confusion matrices. Add them here if a later module needs
them.

## Structures

### Public interface

```python
def accuracy_score(y_true, y_pred) -> float
def log_loss(y_true, proba, eps=1e-15) -> float
def mean_squared_error(y_true, y_pred) -> float
def r2_score(y_true, y_pred) -> float
```

### Classes and data structures

None: plain functions returning Python floats.

### Contracts

- `y_true` and `y_pred` are 1-d arrays of the same length; a length
  mismatch, a 2-d target or an empty input raises `ValueError`.
- **`accuracy_score`** compares labels with `==`, so labels can be any type.
- **`log_loss`** takes probabilities, not labels, in one of two layouts:
  - **binary:** `proba` is 1-d, the probability of class 1, and `y_true` is
    in {0, 1};
  - **multiclass:** `proba` is `(n, K)`, each row a distribution, and
    `y_true` holds integer class indices in `0..K-1`.

  Probabilities are clipped to `[eps, 1 - eps]` so a confident wrong answer
  costs about `-log(1e-15) ≈ 34.5` instead of `inf`. The result is the
  **mean** negative log-likelihood (natural log). Labels outside the
  allowed range raise `ValueError`.
- **`mean_squared_error`** is the mean of squared residuals.
- **`r2_score`** is `1 - SS_res / SS_tot`. It can be negative (worse than
  predicting the mean). When `y_true` is constant (`SS_tot = 0`) it returns
  1.0 for a perfect prediction and 0.0 otherwise, as scikit-learn does.

### Dependencies

NumPy only. Used by `splits.cross_val_score` (as a passed-in callable, not
an import) and by tests in every module.

## Tests

`tests/test_metrics.py`: each metric matches scikit-learn's to 1e-12 on
random data (log-loss with probabilities kept away from the clip
threshold); accuracy is 1 for a perfect prediction and works with string
labels; binary log-loss equals multiclass log-loss with `[1 - p, p]`
columns; log-loss of a confident wrong answer is finite; R² is 1 for a
perfect fit, 0 for predicting the mean, negative for a bad fit, and follows
the constant-target rule; and mismatched lengths raise.

## Code walkthrough

### `_check_pair`: shared validation

Converts both inputs with `np.asarray` and raises `ValueError` if `y_true`
is not 1-d, is empty, or has a different length from `y_pred`. It checks
`len(y_pred)` rather than its full shape because `log_loss` legitimately
takes a 2-d `proba`; the metrics that need a 1-d prediction check that
themselves (or rely on broadcasting failing loudly). Without this check,
NumPy broadcasting would silently compare a `(n,)` array with an `(n, 1)`
one and return the mean of an `(n, n)` matrix.

### `accuracy_score`

`np.mean(y_true == y_pred)`: the elementwise `==` gives a boolean array,
and the mean of booleans is the fraction of `True`. Because it uses `==`,
labels can be strings or any other comparable type.

### `log_loss`

```python
if proba.ndim == 1:
    proba = np.column_stack([1.0 - proba, proba])
p_true = np.clip(proba[np.arange(n), labels], eps, 1.0 - eps)
return float(-np.mean(np.log(p_true)))
```

- **One code path.** A binary probability vector becomes two columns
  `[1 − p, p]`, so binary and multiclass share the multiclass formula
  `−(1/n) Σᵢ log P(yᵢ | xᵢ)`.
- **Picking each row's true-class probability.**
  `proba[np.arange(n), labels]` is NumPy's paired fancy indexing: it takes
  element `(i, labels[i])` for each `i`, which is the vectorised form of the
  one-hot sum `Σₖ 1[yᵢ = k] log pᵢₖ`.
- **Label check.** `labels = y_true.astype(int)` and then
  `np.array_equal(labels, y_true)` rejects labels like 0.5 that the cast
  would silently truncate. Labels outside `0..K−1` would otherwise index the
  wrong column, or raise an `IndexError` with a less useful message.
- **Clipping.** A probability of exactly 0 for the true class would give
  `log 0 = −inf`. Clipping to `eps = 1e-15` caps the cost of one confident
  wrong answer at about 34.5 nats. The upper clip at `1 − eps` only matters
  for symmetry with scikit-learn.

A model that has logits should prefer `numerics.log_softmax` (or
`log_sigmoid`) to computing probabilities and then taking logs here; this
function is the evaluation metric, not a training loss.

### `mean_squared_error`

`np.mean((y_true − y_pred)²)`, with `y_true` cast to float so integer
targets do not cause integer arithmetic surprises.

### `r2_score`

`1 − SS_res / SS_tot`, where `SS_tot` is the squared error of the best
constant predictor (the mean). So R² measures the fraction of variance the
model explains beyond that baseline, and is negative when the model is
worse than the baseline. When `y_true` is constant, `SS_tot = 0` and the
ratio is undefined; returning 1.0 for a perfect prediction and 0.0
otherwise follows scikit-learn (its default `force_finite=True`), so
comparisons with it never hit a NaN.

### Changes from the design

None.
