# `mlfs/generative/base.py`

Status: Walkthrough done
Module: 3, generative classifiers
Derivation: `notes/generative.md` (notes 4 intro: Bayes rule and the
`arg max_y p(x|y)p(y)` rule)

## Purpose

Every model in Module 3 is a **generative classifier**: it fits a class
prior `p(y)` and a class-conditional density `p(x | y)` by maximum
likelihood, then classifies with Bayes' rule (notes ch. 4, intro):

```
p(y = k | x) = p(x | y = k) p(y = k) / Σ_l p(x | y = l) p(y = l)
predict(x)   = arg max_k  p(x | y = k) p(y = k)
```

The four models (`LDA`, `QDA`, `BernoulliNB`, `MultinomialNB`) differ only
in `p(x | y)`. Everything else is the same for all of them, and lives
here:

- turning labels into class indices, counting the classes and fitting
  (or accepting) the prior `πₖ = p(y = k)`;
- the joint log-likelihood `log p(x, y = k) = log p(x | y = k) + log πₖ`,
  assembled from the subclass's class-conditional term;
- Bayes' rule **in log space**: the posterior is
  `log_softmax` of the joint log-likelihood over classes, so a density of
  `exp(−800)` never underflows to `0/0` (the plan's "work in log space
  throughout");
- `predict`, `predict_proba`, `predict_log_proba`, `score` and the
  average log-likelihood `ℓ/n` used by the tests.

A subclass implements two hooks: `_fit_conditional(X, idx)` (the
closed-form MLE of `p(x | y)` from the rows of each class) and
`_conditional_log_likelihood(X)` (the `(n, K)` matrix
`log p(xᵢ | y = k)`). It may also override `_check_features(X)` to
validate or transform its inputs (naive Bayes binarises or checks counts).

Callers: `gda.py` and `naive_bayes.py`; the tests; the Module 3
experiment through the models.

Out of scope: sample weights, partial or online fitting, the
denominator-free `arg max` shortcut as a separate code path (`predict`
uses the joint log-likelihood directly, which is the same thing), and
anything that is not a closed-form generative model.

## Structures

### Notation

| Code | Notes (ch. 4) | Meaning |
|---|---|---|
| `K` (`len(classes_)`) | 2 classes `{0, 1}` in 4.1 and 4.2 | Number of classes; the code allows `K ≥ 2` |
| `priors_[k]` | `p(y = k)`; for `K = 2`, `priors_[1]` is `φ` (4.1) or `φ_y` (4.2) | Class prior `πₖ` |
| `class_count_[k]` | `Σᵢ 1{y⁽ⁱ⁾ = k}` | Training examples in class `k` |
| `_conditional_log_likelihood(X)[i, k]` | `log p(x⁽ⁱ⁾ \| y = k)` | From the subclass |
| `predict_joint_log_proba(X)[i, k]` | `log p(x⁽ⁱ⁾ \| y = k) p(y = k)` | Bayes' numerator, in logs |
| `predict_proba(X)[i, k]` | `p(y = k \| x⁽ⁱ⁾)` | Bayes' rule |
| `log_likelihood(X, y)` | `ℓ / n` | Mean joint log-likelihood `(1/n) Σᵢ log p(x⁽ⁱ⁾, y⁽ⁱ⁾)` |
| class indices `0..K−1` | classes `0, 1` | Sorted labels, as `core.validation.encode_labels` gives them |

### Public interface

```python
class GenerativeClassifier:
    def __init__(self, priors=None): ...
    def fit(self, X, y) -> "GenerativeClassifier": ...
    def predict_joint_log_proba(self, X) -> np.ndarray: ...   # (n, K)
    def predict_log_proba(self, X) -> np.ndarray: ...         # (n, K)
    def predict_proba(self, X) -> np.ndarray: ...             # (n, K)
    def predict(self, X) -> np.ndarray: ...                   # (n,) labels
    def score(self, X, y) -> float: ...                       # accuracy
    def log_likelihood(self, X, y) -> float: ...              # ℓ / n

    # hooks for subclasses
    def _fit_conditional(self, X, idx) -> None: ...
    def _conditional_log_likelihood(self, X) -> np.ndarray: ...  # (n, K)
    def _check_features(self, X) -> np.ndarray: ...
```

### Class and function reference

#### `GenerativeClassifier` (class)

The base of every Module 3 model: a classifier that models `p(y)` and
`p(x | y)` and predicts with Bayes' rule. It is not used directly;
subclasses supply `p(x | y)`. It holds the fitted attributes in the table
below.

- `__init__(priors=None)`: `priors` is either `None` (fit them: the MLE
  `πₖ = class_count_[k] / n`) or a length-`K` array of positive numbers
  summing to 1, in the order of the sorted labels. Validated in `fit`,
  once `K` is known. Matches scikit-learn's `priors` (LDA, QDA) and
  `class_prior` (naive Bayes).
- `fit(X, y)`: checks `X` with `core.validation.check_X` and then
  `_check_features`; encodes `y` with `core.validation.encode_labels`;
  requires at least two classes and equal lengths; stores `classes_`,
  `class_count_`, `priors_` and `n_features_in_`; then calls
  `_fit_conditional(X, idx)`. Returns `self`.
- `predict_joint_log_proba(X)`: `(n, K)`, entry `[i, k]` is
  `log p(xᵢ | y = k) + log πₖ`. Entries may be `−inf` (a naive Bayes
  model with `alpha = 0` that meets a feature value it never saw).
- `predict_log_proba(X)`: `(n, K)`, the log-posterior: the joint
  log-likelihood minus its `logsumexp` over classes
  (`core.numerics.log_softmax`). A row whose joint log-likelihoods are all
  `−inf` (the notes' `0/0` in 4.2.1) is all NaN, without a warning.
- `predict_proba(X)`: `exp` of `predict_log_proba`; rows sum to 1 (NaN
  rows as above).
- `predict(X)`: `classes_[arg max_k]` of the joint log-likelihood, which
  is the notes' rule `arg max_y p(x|y)p(y)` (the denominator `p(x)` is
  the same for every class). On an all-`−inf` row it returns
  `classes_[0]`.
- `score(X, y)`: accuracy of `predict`; a label not seen in `fit` raises
  `ValueError`.
- `log_likelihood(X, y)`: the mean joint log-likelihood
  `(1/n) Σᵢ log p(xᵢ, yᵢ)` under the fitted parameters, the notes' `ℓ`
  divided by `n`. This is what `fit` maximises, so the tests check that
  any perturbation of the fitted parameters lowers it.

Subclass hooks:

- `_fit_conditional(X, idx)`: given the checked `X` `(n, p)` and the
  class indices `idx` `(n,)`, fit and store the parameters of
  `p(x | y = k)` for every `k`. `class_count_` and `priors_` are already
  set.
- `_conditional_log_likelihood(X)`: `(n, K)` matrix of
  `log p(xᵢ | y = k)` for an already-checked `X`.
- `_check_features(X)`: called on every checked `X` (in `fit` and in
  every prediction method) after the width check; returns the array the
  model should use. The default returns `X` unchanged.

#### Internal helpers

| Helper | What it does |
|---|---|
| `GenerativeClassifier._check_fitted()` | Raises `RuntimeError` if `classes_` is not set |
| `GenerativeClassifier._prepare(X)` | `check_X` against `n_features_in_`, then `_check_features`: the one input path for every prediction method |
| `GenerativeClassifier._resolve_priors(counts)` | Returns the MLE `counts / n`, or the validated user `priors` (`ValueError` on wrong length, a non-positive entry or a sum off 1 by more than `1e-8`) |

### Classes and data structures

Fitted attributes shared by every model:

| Field | Type | Meaning |
|---|---|---|
| `classes_` | `(K,)` | The labels, sorted; their dtype is kept (strings stay strings) |
| `class_count_` | `(K,)` float | Training examples per class |
| `priors_` | `(K,)` float | `πₖ`, summing to 1 |
| `n_features_in_` | int | `p` |

### Contracts

- Inputs are never modified; `X` is copied by `check_X`.
- Labels may be any sortable type. `fit` needs `K ≥ 2` (a one-class
  model would always predict that class).
- Posterior probabilities are computed in log space only; nothing
  exponentiates a density before normalising.
- Prediction-time labels go through `core.validation.lookup_labels`, so an
  unseen label raises rather than counting as an error.
- `priors` given by the user are used as they are; the MLE of the
  class-conditional parameters is unaffected by them.

### Dependencies

NumPy; `mlfs.core.validation` (`check_X`, `encode_labels`,
`lookup_labels`); `mlfs.core.numerics` (`log_softmax`);
`mlfs.core.metrics` (`accuracy_score`). Used by `gda.py` and
`naive_bayes.py`. It imports no other model package.

`lookup_labels` is new in `core.validation` with this module: it was
`glm.base._lookup_labels`, and moving it to `core` lets both packages use
it without one importing the other. `glm` now imports it from `core`.

## Tests

`tests/test_generative_base.py` (the base name exists in three packages,
so the package-prefixed rule applies), with a tiny subclass defined in the
test whose `p(x | y = k)` is a unit-variance Gaussian at a fitted mean
(so every number can be computed by hand):

1. **Bayes' rule.** `predict_proba` equals `p(x|y)p(y) / Σ` computed
   directly with `exp`, on inputs where that is safe; rows sum to 1;
   `predict` is the arg max of `predict_proba`.
2. **Log space.** With features of size 1000 (so `p(x | y)` underflows to
   0 for every class), `predict_proba` is finite and equals the
   probabilities from the shifted joint log-likelihood.
3. **Priors.** Fitted priors are `class_count_ / n`; user priors are used
   as given and shift `predict_joint_log_proba` by `log` of their ratio;
   wrong length, a zero, or a sum of 0.9 raise `ValueError`.
4. **`log_likelihood`** equals the mean of `predict_joint_log_proba` at
   each example's own class.
5. **All-`−inf` rows.** A subclass that returns `−inf` for every class
   gives a NaN row in `predict_proba` without a `RuntimeWarning`, and
   `predict` returns `classes_[0]`.
6. **Behaviour.** String labels round-trip; one class raises; mismatched
   lengths raise; an unseen label in `score` raises; a wrong feature
   count raises; calling `predict` before `fit` raises `RuntimeError`;
   inputs are not modified.

`lookup_labels` gets its own tests in `tests/test_validation.py`.

## Code walkthrough

### `fit`

```python
X = self._check_features(check_X(X))
classes, idx = encode_labels(y)          # + length and K >= 2 checks
counts = np.bincount(idx, minlength=K)
priors = self._resolve_priors(counts)    # counts / n, or the user's, validated
self.classes_, self.class_count_, self.priors_, self.n_features_in_ = ...
self._fit_conditional(X, idx)
```

Everything is validated before any attribute is set, so a failed `fit`
leaves a fresh model unfitted. `_resolve_priors` accepts user priors
only if they have length `K`, are positive and finite, and sum to 1
within `1e-8`.

### Prediction

Every prediction method goes through `_prepare(X)`: `_check_fitted`,
`check_X(X, n_features=n_features_in_)`, then the subclass's
`_check_features`. From there:

```python
predict_joint_log_proba(X) = _conditional_log_likelihood(X) + log(priors_)
predict_log_proba(X)       = log_softmax(joint, axis=1)   # errstate(invalid="ignore")
predict_proba(X)           = exp(predict_log_proba(X))
predict(X)                 = classes_[argmax(joint, axis=1)]
```

`log_softmax` subtracts `logsumexp` over classes, which is the log of
Bayes' denominator `p(x)`; `logsumexp` shifts by the row maximum, so the
largest term is `exp(0)` and nothing underflows. On a row that is all
`−inf`, `logsumexp` is `−inf` and `−inf − (−inf)` is NaN; the `errstate`
silences the warning, because that NaN is the intended answer (the notes'
`0/0`). `predict` skips the normalisation altogether, as the notes'
`arg max` does, and computes the joint log-likelihood before touching
`classes_`, so an unfitted model raises `RuntimeError` rather than
`AttributeError`.

`score` and `log_likelihood` encode `y` with `core.validation.lookup_labels`
so an unseen label raises; `log_likelihood` picks each row's own-class
entry of the joint log-likelihood with fancy indexing and averages.

### Changes from the design

- `predict` evaluates the joint log-likelihood first (see above); the
  first version indexed `classes_` first and raised `AttributeError` on
  an unfitted model, which the behaviour test caught.
- `GenerativeClassifier` is also exported from `mlfs.generative`.
- Otherwise as designed.
