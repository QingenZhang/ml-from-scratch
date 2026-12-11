# `mlfs/core/metrics.py`

Status: Design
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

*Added after implementation.*
