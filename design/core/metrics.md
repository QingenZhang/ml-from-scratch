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

### Class and function reference

The file has no classes.

#### `accuracy_score(y_true, y_pred)`

The fraction of predicted labels that equal the true labels. The headline
score for classifiers.

- **Arguments:** `y_true`, `y_pred`, 1-d arrays of labels of any type, the
  same length.
- **Returns:** a float in [0, 1].
- **Raises:** `ValueError` for empty, 2-d or different-length inputs.

#### `log_loss(y_true, proba, eps=1e-15)`

Mean negative log-likelihood (cross-entropy) of the true labels under the
predicted probabilities. Rewards calibrated probabilities, not just right
answers.

- **Arguments:** `y_true`, integer class labels; `proba`, either a 1-d
  array of P(class 1) for binary labels in {0, 1}, or an `(n, K)` array of
  class probabilities for labels in `0..K−1`; `eps`, the clip applied to
  probabilities so a confident wrong answer costs about 34.5 instead of
  infinity.
- **Returns:** a float ≥ 0, in nats.
- **Raises:** `ValueError` for mismatched lengths, a `proba` with more than
  2 dimensions, or labels that are not integers in range.

#### `mean_squared_error(y_true, y_pred)`

The mean of the squared residuals. The training loss of least squares and
the basic regression score.

- **Arguments:** `y_true`, `y_pred`, 1-d numeric arrays of the same length.
- **Returns:** a float ≥ 0.
- **Raises:** `ValueError` for empty, 2-d or different-length inputs.

#### `r2_score(y_true, y_pred)`

The coefficient of determination, `1 − SS_res / SS_tot`: the fraction of
the variance in `y_true` the predictions explain, compared with always
predicting the mean.

- **Arguments:** as for `mean_squared_error`.
- **Returns:** a float ≤ 1; 1 is perfect, 0 is no better than the mean, and
  negative is worse. For a constant `y_true`, 1.0 if the prediction is
  perfect, else 0.0.
- **Raises:** as `mean_squared_error`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_check_pair(y_true, y_pred, pred_1d=True)` | Converts both to arrays and raises `ValueError` unless `y_true` is 1-d, non-empty and as long as `y_pred`, and (when `pred_1d`) `y_pred` is 1-d too; `log_loss` passes `pred_1d=False` |

### Classes and data structures

None: plain functions returning Python floats.

### Contracts

- `y_true` and `y_pred` are 1-d arrays of the same length; a length
  mismatch, a 2-d target, a 2-d prediction (including an `(n, 1)`
  column) or an empty input raises `ValueError`. The one exception is
  `log_loss`'s `proba`, which may be `(n, K)`.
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
the constant-target rule; mismatched lengths raise; and an `(n, 1)`
column prediction raises for accuracy, MSE and R² instead of
broadcasting.

## Code walkthrough

### `_check_pair`: shared validation

Converts both inputs with `np.asarray` and raises `ValueError` if `y_true`
is not 1-d, is empty, or has a different length from `y_pred`, and, by
default, if `y_pred` is not 1-d. `log_loss` legitimately takes a 2-d
`proba`, so it passes `pred_1d=False` and checks its own layout. Without
the 1-d check, NumPy broadcasting silently combines a `(n,)` array with an
`(n, 1)` one into an `(n, n)` matrix: a perfect column prediction of
`[1, 2, 3]` used to score MSE 1.33 and R² −5. Broadcasting does not fail
loudly here, which is why the check is in the shared helper rather than
left to each metric.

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

- 12 Dec 2026: `mean_squared_error` and `r2_score` did not check that
  `y_pred` is 1-d, so an `(n, 1)` column broadcast to `(n, n)` and gave a
  wrong score with no error. The 1-d check moved from `accuracy_score`
  into `_check_pair` (with `pred_1d=False` for `log_loss`), so every
  label or value metric now rejects it.
