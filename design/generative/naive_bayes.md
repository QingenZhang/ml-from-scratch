# `mlfs/generative/naive_bayes.py`

Status: Walkthrough done
Module: 3, generative classifiers
Derivation: `notes/generative.md` (notes 4.2 naive Bayes, 4.2.1 Laplace
smoothing, 4.2.2 event models for text classification)

## Purpose

Naive Bayes for discrete features, in the two event models of notes
4.2.2, each with Laplace smoothing. Both assume the features are
conditionally independent given the class (the NB assumption), fit the
per-class probabilities by counting, and classify with Bayes' rule in log
space (`base.GenerativeClassifier`).

**Bernoulli event model (`BernoulliNB`, notes 4.2 and 4.2.1).** Each
feature `xⱼ ∈ {0, 1}` (word `j` of the vocabulary appears in the
document, or not):

```
p(x | y = k) = Πⱼ φ_{j|k}^{xⱼ} (1 − φ_{j|k})^{1 − xⱼ}
φ_{j|k} = (α + Σᵢ 1{xⱼ⁽ⁱ⁾ = 1 ∧ y⁽ⁱ⁾ = k}) / (2α + Σᵢ 1{y⁽ⁱ⁾ = k})
```

With `α = 1` this is the notes' Laplace-smoothed estimate (4.2.1: add 1
to the numerator, 2 to the denominator, because `xⱼ` takes 2 values);
with `α = 0` it is the unsmoothed MLE of 4.2.

**Multinomial event model (`MultinomialNB`, notes 4.2.2).** A document
is a sequence of word indices `x₁..x_{dᵢ}`, each drawn from the same
class-specific distribution over the `|V|` words. Its likelihood depends
on the sequence only through the **word counts** `cᵥ = Σⱼ 1{xⱼ = v}`:

```
p(x | y = k) = Πⱼ φ_{xⱼ|k} = Πᵥ φ_{v|k}^{cᵥ}
φ_{v|k} = (α + Σᵢ 1{y⁽ⁱ⁾ = k} cᵥ⁽ⁱ⁾) / (α|V| + Σᵢ 1{y⁽ⁱ⁾ = k} dᵢ)
```

So the model takes the `(n, |V|)` count matrix as `X` (the usual
"bag of words"), and `bag_of_words` converts the notes' sequence
representation into it. There is no multinomial coefficient: the notes'
model is the probability of the *sequence*, which is exactly
`Πᵥ φᵥ^{cᵥ}`. With `α = 1` this is the notes' smoothed estimate (add 1
and `|V|`).

**Class priors** are the unsmoothed MLE `class_count / n` from the base,
as in the notes ("it usually doesn't matter much whether we apply Laplace
smoothing to `φ_y`"), unless `priors` is given.

**`alpha = 0` is allowed**, so the notes' failure in 4.2.1 can be
reproduced: a word never seen with any class has `φ = 0` for every class,
so every joint log-likelihood is `−inf` and the posterior is `0/0`, which
`predict_proba` reports as NaN. The log-likelihood uses the convention
`0 · log 0 = 0` (a feature value that never occurs costs nothing), and
`c · log 0 = −inf` for `c > 0`.

Callers: the tests. The Module 3 figure is about GDA against logistic
regression; naive Bayes has no figure of its own (see
`design/experiments/generative_learning_curve.md`).

Out of scope: Gaussian and categorical (`kⱼ`-valued) naive Bayes,
complement naive Bayes, TF-IDF, online (`partial_fit`) training, sparse
matrices.

## Structures

### Notation

| Code | Notes (4.2) | Meaning |
|---|---|---|
| `alpha` | the `1` added in Laplace smoothing | Pseudo-count per feature value; **not** a penalty `λ`, and not the learning rate `α` |
| `BernoulliNB.feature_prob_[k, j]` | `φ_{j\|y=k}` | `p(xⱼ = 1 \| y = k)` |
| `MultinomialNB.feature_prob_[k, v]` | `φ_{k\|y}` in 4.2.2 (word `k`, class `y`) | `p(word = v \| y = k)`; the notes reuse `k` for the word, the code uses `k` for the class |
| `feature_count_[k, j]` | `Σᵢ 1{xⱼ⁽ⁱ⁾ = 1 ∧ y⁽ⁱ⁾ = k}` (Bernoulli), `Σᵢ Σⱼ 1{xⱼ⁽ⁱ⁾ = v ∧ y⁽ⁱ⁾ = k}` (multinomial) | Numerator counts before smoothing |
| `p` (`n_features_in_`) | `d` (Bernoulli), `\|V\|` (multinomial) | Vocabulary size |
| row sum of `X` (multinomial) | `dᵢ` | Document length |
| word indices `0..\|V\|−1` | `1..\|V\|` | Off by one |
| `priors_[1]` (`K = 2`) | `φ_y` | `p(y = 1)` |

### Public interface

```python
class BernoulliNB(GenerativeClassifier):
    def __init__(self, alpha=1.0, binarize=0.0, priors=None): ...

class MultinomialNB(GenerativeClassifier):
    def __init__(self, alpha=1.0, priors=None): ...

def bag_of_words(documents, n_words) -> np.ndarray: ...   # (n, n_words) counts

# both inherit: fit, predict_joint_log_proba, predict_log_proba,
#               predict_proba, predict, score, log_likelihood
```

### Class and function reference

#### `BernoulliNB` (class)

Naive Bayes in the Bernoulli (multi-variate Bernoulli) event model: one
independent coin per feature and class. Use it for binary features, such
as "word `j` occurs in the document".

- `__init__(alpha=1.0, binarize=0.0, priors=None)`: `alpha ≥ 0` is the
  Laplace pseudo-count; `binarize` is a threshold, features above it
  become 1 and the rest 0 (scikit-learn's convention); `binarize=None`
  means the input must already be 0/1 and anything else raises
  `ValueError`. `alpha < 0` raises `ValueError`.
- `fit(X, y)` (inherited): stores `feature_count_`, `feature_prob_` and
  `feature_log_prob_`.
- Inherited prediction methods; `predict_joint_log_proba` is
  `Σⱼ [xⱼ log φ_{j|k} + (1 − xⱼ) log(1 − φ_{j|k})] + log πₖ`.

#### `MultinomialNB` (class)

Naive Bayes in the multinomial event model: each word of a document is
an independent draw from one distribution over the vocabulary per class.
Use it for word counts.

- `__init__(alpha=1.0, priors=None)`: `alpha ≥ 0`; `ValueError` below.
- `fit(X, y)` (inherited): `X` is `(n, |V|)` non-negative counts (floats
  allowed, as scikit-learn allows); stores `feature_count_`,
  `feature_prob_` and `feature_log_prob_`. Negative entries raise
  `ValueError` (in prediction too). A class whose documents are all
  empty, with `alpha = 0`, has `0/0` probabilities and raises
  `ValueError`.
- Inherited prediction methods; `predict_joint_log_proba` is
  `Σᵥ cᵥ log φ_{v|k} + log πₖ`.

#### `bag_of_words(documents, n_words)`

Converts the notes' multinomial-model representation, a document as a
sequence of word indices `(x₁, …, x_{dᵢ})` of any length, into the count
matrix `MultinomialNB` takes.

- **Arguments:** `documents`, a sequence of `n` sequences of integer word
  indices in `0..n_words−1` (lengths may differ; an empty document is
  allowed); `n_words`, the vocabulary size `|V|`.
- **Returns:** `(n, n_words)` float array; entry `[i, v]` is how often
  word `v` occurs in document `i`.
- **Raises:** `ValueError` for an index outside `0..n_words−1`, a
  non-integer index, or `n_words < 1`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_check_alpha(alpha)` | Returns `float(alpha)`; `ValueError` if negative or not finite |
| `_log_prob(num, den)` | `log(num / den)` element-wise with `log 0 = −inf` silenced (the `alpha = 0` case) |
| `_count_log_likelihood(C, log_P)` | `C @ log_Pᵀ` with `0 · log 0 = 0` and `c · log 0 = −inf` for `c > 0`: the finite part by a matrix product with `−inf` replaced by 0, then `−inf` wherever a positive count meets a zero probability |
| `BernoulliNB._check_features(X)` | Thresholds at `binarize`, or checks the input is 0/1 when `binarize=None` |
| `BernoulliNB._fit_conditional(X, idx)` | Counts ones per class with `np.add.at`, then the smoothed `φ` and its logs, `log φ` and `log(1 − φ)` |
| `BernoulliNB._conditional_log_likelihood(X)` | `_count_log_likelihood(X, log φ) + _count_log_likelihood(1 − X, log(1 − φ))` |
| `MultinomialNB._check_features(X)` | `ValueError` on a negative entry |
| `MultinomialNB._fit_conditional(X, idx)` | Word counts per class with `np.add.at`, then the smoothed `φ` |
| `MultinomialNB._conditional_log_likelihood(X)` | `_count_log_likelihood(X, log φ)` |

### Classes and data structures

Fitted attributes, beyond the base's:

| Field | Type | Meaning |
|---|---|---|
| `feature_count_` | `(K, p)` float | Unsmoothed counts (ones per feature, or word totals) |
| `feature_prob_` | `(K, p)` float | `φ`; Bernoulli entries in `[0, 1]`, multinomial rows sum to 1 |
| `feature_log_prob_` | `(K, p)` float | `log φ` (may be `−inf` when `alpha = 0`); scikit-learn's name |
| `_log_one_minus_` (Bernoulli) | `(K, p)` float | `log(1 − φ)` |

### Contracts

- `alpha` is a pseudo-count per feature value, as in scikit-learn's
  `BernoulliNB(alpha)` and `MultinomialNB(alpha)`: `alpha = 1` is Laplace
  smoothing, `0 < alpha < 1` is Lidstone smoothing. Equivalently, it
  adds `alpha` fake examples of every outcome to each class: for
  Bernoulli, one all-ones and one all-zeros row; for multinomial, one
  occurrence of every word.
- scikit-learn clips `alpha` below `1e-10` up to `1e-10` unless
  `force_alpha=True`; this file never clips, so `alpha = 0` is the
  notes' MLE.
- Everything after counting is in log space; `predict_proba` follows the
  base's NaN rule for an all-`−inf` row.

### Dependencies

NumPy; `mlfs.generative.base` (`GenerativeClassifier`). It does not
import `gda.py`.

## Tests

`tests/test_naive_bayes.py`. Data: fixtures `binary_counts` (Bernoulli:
`n = 300`, `p = 20`, `K = 3`, each class with its own `φ`) and
`word_counts` (multinomial: `n = 300` documents of 5 to 40 words from a
vocabulary of 30, `K = 3`), added to `tests/conftest.py`.

1. **Gradient check (stationarity of the MLE).** With `alpha = 0` and
   data where no `φ` is 0 or 1, the central-difference gradient of
   `ℓ/n` is below `1e-7`: with respect to `logit φ_{j|k}` for Bernoulli,
   and to the softmax parameters of each class's word distribution for
   multinomial (so `φ` stays on the simplex).
2. **Agreement with scikit-learn.** For `alpha` in `{1, 0.5}`:
   `BernoulliNB(alpha=…, binarize=…)` and `MultinomialNB(alpha=…)`
   agree on `feature_log_prob_`, `class_log_prior_` (against
   `log priors_`), `predict_joint_log_proba`, `predict_proba` and
   `predict` to `1e-10`. Bernoulli is checked on real-valued input with
   `binarize=0.5` as well as on 0/1 input.
3. **Invariants.**
   - **Laplace smoothing is fake data.** `alpha = 1` gives the same
     `feature_prob_` as `alpha = 0` fitted on the data plus, per class,
     one all-ones and one all-zeros row (Bernoulli), or one document
     containing every word once (multinomial).
   - **The multinomial `φ` rows sum to 1** for every `alpha` (notes
     4.2.1, "check this yourself"); Bernoulli `φ` lies strictly in
     `(0, 1)` when `alpha > 0`.
   - **The notes' NeurIPS example.** A word that never occurs in
     training, present in a test document: with `alpha = 0` the joint
     log-likelihood is `−inf` for every class and `predict_proba` is NaN
     (the notes' `0/0`); with `alpha = 1` it is finite and rows sum to 1.
   - **Bag of words.** `bag_of_words` on random sequences then
     `MultinomialNB` gives the same `feature_prob_` as the notes' double
     sum `Σᵢ Σⱼ 1{xⱼ⁽ⁱ⁾ = v ∧ y⁽ⁱ⁾ = k}` written out with loops in the
     test; the joint log-likelihood equals `Σⱼ log φ_{xⱼ|k} + log πₖ`
     over the sequence; permuting a document's words changes nothing.
4. **Behaviour.** Negative counts raise; non-0/1 input with
   `binarize=None` raises; `alpha < 0` raises; `bag_of_words` rejects an
   out-of-range index and returns zeros for an empty document; string
   labels round-trip; inputs are not modified.

## Code walkthrough

### Helpers

- `_log_prob(num, den)`: `log num − log den` under
  `errstate(divide="ignore")`, so a zero count with `alpha = 0` gives
  `−inf` quietly.
- `_count_log_likelihood(C, log_P)`: the core of both models,
  `Σⱼ C[i, j] log P[k, j]`.
  ```python
  impossible = ~isfinite(log_P)                     # φ = 0
  out = C @ where(impossible, 0, log_P).T           # 0·log 0 treated as 0
  hits = (C > 0) @ impossible.T                     # positive count on a φ = 0 outcome
  out[hits > 0] = −inf
  ```
  A plain `C @ log_Pᵀ` would compute `0 · (−inf) = NaN` for an
  impossible word that is absent, poisoning the whole row; this keeps the
  convention that an absent impossible word costs nothing and a present
  one makes the class impossible. When every `φ > 0` (any `alpha > 0`)
  it is a single matrix product.

### `BernoulliNB`

`_check_features` thresholds (`X > binarize`) or checks 0/1.
`_fit_conditional` counts ones per class with `np.add.at`, then

```python
num = ones + α;  den = class_count + 2α         # notes 4.2.1 with α = 1
φ = num / den;   log φ = _log_prob(num, den);   log(1 − φ) = _log_prob(den − num, den)
```

`log(1 − φ)` is computed from the counts as `log((den − num)/den)`, not
as `log1p(−φ)`, so it is exact when `φ` is near 1 and `−inf` exactly
when `φ = 1`. The likelihood is two `_count_log_likelihood` calls, one
for the ones (`X`, `log φ`) and one for the zeros (`1 − X`, `log(1 − φ)`).

### `MultinomialNB`

`_check_features` rejects negative counts. `_fit_conditional` sums the
counts per class (`np.add.at`), adds `α`, and normalises by the row sum,
which is `α|V| + Σᵢ 1{y⁽ⁱ⁾ = k}dᵢ`: the notes' denominator, without
needing the document lengths separately. A row sum of 0 (`alpha = 0`
and a class with only empty documents) raises. The likelihood is one
`_count_log_likelihood(X, log φ)`.

### `bag_of_words`

A loop over documents (they differ in length), each a `np.bincount` of
its word indices after checking they are integers in range. An empty
document is a row of zeros.

### What the tests show

- Both models match scikit-learn's `feature_log_prob_`,
  `class_log_prior_`, joint log-likelihood and probabilities to about
  `1e-14`, for `alpha` 1 and 0.5, and with `binarize = 0.5`.
- **Laplace is fake data**: `alpha = 1` equals `alpha = 0` fitted with one
  all-ones and one all-zeros row per class (Bernoulli), or one document
  with every word once (multinomial), to `1e-14`.
- The notes' NeurIPS example: with `alpha = 0` an unseen word gives
  `−inf` for every class and NaN probabilities; with `alpha = 1` they are
  finite.
- The `bag_of_words` count matrix gives the same `φ` as the notes' double
  sum written with Python loops over the sequences.

### Changes from the design

- The `word_counts` fixture draws each class's word distribution from a
  Dirichlet(5) rather than Dirichlet(1): with Dirichlet(1) some words were
  so rare that they never occurred, so the `alpha = 0` MLE had `φ = 0`
  and the stationarity test could not run.
- An extra test checks the `0 · log 0 = 0` convention directly (an
  impossible word absent from the test document is harmless).
- Otherwise as designed.
