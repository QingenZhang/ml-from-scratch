# `mlfs/glm/softmax.py`

Status: Walkthrough done
Module: 2, GLMs
Derivation: `notes/glm.md` (notes 2.3 multi-class classification, eqs.
2.9 to 2.19; 3.1 to 3.2 for the GLM view)

## Purpose

Softmax (multinomial logistic) regression for `K ≥ 2` classes:
`P(y = k | x) = softmax(θ₁ᵀx, …, θ_Kᵀx)ₖ` (notes eq. 2.11), fitted by
maximum likelihood with the cross-entropy loss of eq. 2.14. As with
logistic regression, this file describes only the **categorical family**,
and `GLM` in `base.py` supplies the loss and solvers. It is the one family
with a vector natural parameter (`m = K`), so it is what makes the base
class's `(d, m)` parameter layout and Kronecker-structured Hessian
necessary.

The family:

| Piece | Categorical(φ₁..φ_K) |
|---|---|
| Natural parameter | `η ∈ ℝᴷ` (the logits `t` of notes 2.3) |
| `T(y)` | the one-hot vector `e_y` |
| `a(η)` | `logsumexp(η)` |
| `∇a(η)` (response) | `softmax(η) = φ` |
| `∇²a(η)` (IRLS weight) | `diag(φ) − φφᵀ` |
| Canonical link | `log μ`, up to an additive constant (see below) |
| `b(y)` | `1` |

With these, the base class's gradient `X̃ᵀ(Φ − Y)/n` is notes eq. 2.19
(divided by `n`), one column per class.

**Parameterisation.** The notes use `K` parameter vectors, one per class,
and so does this file: `Θ` is `(d, K)`. That parameterisation is
redundant. Adding the same vector `v` to every `θₖ` adds `vᵀx` to every
logit, and the softmax is shift-invariant, so the loss is unchanged. Two
consequences shape the design:

1. **The Hessian is singular** (its null space is `{v ⊗ 1_K}`, of dimension
   `d`, or of dimension 1 when `alpha > 0` because only the intercept row is
   unpenalised). The gradient is always orthogonal to that null space
   (`Σₖ (φₖ − 1{y = k}) = 0`), so in exact arithmetic Newton's direction
   never moves along it. In floating point, a Cholesky factorisation of a
   numerically singular matrix can succeed with a tiny pivot and produce a
   huge step along the null space. A prototype of this design did exactly
   that with `alpha = 0.01`: the class-sum of the intercepts drifted to 4.6
   while the probabilities were right. So `SoftmaxRegression` sets the
   base's `_newton_ridge = 1e-8`, which damps the null-space direction to
   zero; with it the drift was below `1e-8`.
2. **Coefficients are reported centred**: after fitting, `_store`
   subtracts the mean over classes from every row of `Θ` (each feature's
   coefficients, and the intercepts, sum to zero over classes). This
   changes no prediction, gives one canonical answer, and is the form
   scikit-learn reports, so `coef_` can be compared directly.

The alternative, fixing `θ_K = 0` (a reference class, `K − 1` free
vectors), is identifiable and has a nonsingular Hessian, but it is not the
notes' form, and the gradient would no longer be eq. 2.19 for every class.
The gate's "trace" step is easier with the notes' form.

Callers: `tests/test_softmax.py`; Module 5's softmax cross-entropy module
reuses the same maths (through `mlfs.core.numerics`, not this file).

Out of scope: one-vs-rest, class weights, label smoothing, L1.

## Structures

### Notation

| Code | Notes (2.3) | Meaning |
|---|---|---|
| `K` (`len(classes_)`) | `k` | Number of classes |
| column `k` of `theta_`, row `k` of `coef_` | `θ_k` | Parameters of class `k` |
| `decision_function(X)` | `t = (θ₁ᵀx, …, θ_kᵀx)` | Logits |
| `predict_proba(X)` | `φ` (eq. 2.11) | Class probabilities |
| `loss_history_` | `ℓ(θ)/n` (eq. 2.15) + penalty | Averaged cross-entropy; the notes' `ℓ` here is already a loss |
| class indices `0..K−1` | classes `1..k` | Off by one |

### Public interface

```python
class Categorical(ExponentialFamily):
    def __init__(self, n_classes: int): ...    # n_outputs = n_classes

class SoftmaxRegression(GLM):
    _newton_ridge = 1e-8
    def __init__(self, solver="newton", alpha=0.0, fit_intercept=True,
                 max_iter=None, tol=None, lr=1.0, line_search=True): ...
    # inherited: fit, decision_function, predict_mean, log_likelihood
    def predict_proba(self, X) -> np.ndarray: ...       # (n, K)
    def predict_log_proba(self, X) -> np.ndarray: ...   # (n, K)
    def predict(self, X) -> np.ndarray: ...             # (n,) labels
    def score(self, X, y) -> float: ...                 # accuracy
```

### Class and function reference

#### `Categorical` (class)

The categorical (one-draw multinomial) distribution over `K` classes as an
exponential family with natural parameter `η ∈ ℝᴷ` (table above). Methods
take `η` and `μ` as `(n, K)`.

- `__init__(n_classes)`: sets `n_outputs = K`. Raises `ValueError` if
  `K < 2`.
- `sufficient_stat(y)`: the one-hot matrix `(n, K)`, `np.eye(K)[y]`, for
  class indices already encoded by `SoftmaxRegression._targets` (the
  family does not re-check them).
- `log_partition(eta)`: `numerics.logsumexp(η, axis=1)`, stable for large
  logits.
- `mean(eta)`: `numerics.softmax(η, axis=1)`.
- `covariance(eta)`: `diag(φᵢ) − φᵢφᵢᵀ` for each row, `(n, K, K)`, built
  without a loop over examples (an `einsum` for the outer products).
- `link(mu)`: `log μ − mean(log μ)` along each row: the logits whose
  softmax is `μ`, centred to sum to zero, so that the default start
  `link(class frequencies)` already satisfies the centring above. Raises
  `ValueError` if any `μ` is not strictly positive (a class absent from
  the training labels cannot happen, because `classes_` comes from the
  labels).
- `log_base_measure(y)`: zeros `(n,)`.

#### `SoftmaxRegression` (class)

Multiclass logistic regression as a `GLM` with the `Categorical` family.

- `__init__(...)`: the `GLM` arguments, unchanged.
- `fit(X, y, theta0=None)`: inherited. `_targets` learns `classes_` with
  `core.validation.encode_labels` (at least two classes), then `_make_family` builds
  `Categorical(len(classes_))`. `theta0`, if given, is `(d, K)`.
  `solver="newton"` is refused above `d·K = 2000` (the base's
  `_max_newton_size`): softmax is the model that hits it first, since its
  Hessian is `K²` times larger than logistic regression's on the same
  features. On MNIST-sized inputs use `solver="gd"`.
- `decision_function(X)`: inherited; the logits, `(n, K)`.
- `predict_mean(X)`, `predict_proba(X)`: the softmax probabilities,
  `(n, K)`, columns in the order of `classes_`.
- `predict_log_proba(X)`: `numerics.log_softmax` of the logits, accurate
  where `log(predict_proba)` would give `−inf`.
- `predict(X)`: `classes_[argmax of the logits]`.
- `score(X, y)`: accuracy of `predict`.
- `log_likelihood(X, y)`: inherited; minus the mean cross-entropy of notes
  eq. 2.15.

With `K = 2` it fits the same probabilities as `LogisticRegression` with
`alpha = 0`; its two coefficient vectors are `±θ/2` of the logistic `θ`
(the centred form of `(0, θ)`). That is a test, not a dependency.

#### Internal helpers

| Helper | What it does |
|---|---|
| `SoftmaxRegression._targets(y, fitting)` | Encodes labels to `(n,)` class indices with `encode_labels` (fitting) or by lookup in `classes_`; raises `ValueError` on fewer than two classes or an unseen label |
| `SoftmaxRegression._make_family()` | Returns `Categorical(len(self.classes_))` |
| `SoftmaxRegression._store(Theta)` | Centres `Θ` across classes, then splits on `fit_intercept`: `coef_ = Θ[1:].T` `(K, p)` and `intercept_ = Θ[0]` `(K,)` with an intercept, `coef_ = Θ.T` and `intercept_ = zeros(K)` without; also writes the centred `Θ` back to `theta_` |

### Classes and data structures

Fitted attributes, beyond the `GLM` ones in `design/glm/base.md`:

| Field | Type | Meaning |
|---|---|---|
| `classes_` | `(K,)` | The labels, sorted |
| `theta_` | `(d, K)` float | Centred: every row sums to zero over classes |
| `coef_` | `(K, p)` float | Row `k` is `θₖ` without the intercept: scikit-learn's layout |
| `intercept_` | `(K,)` float | Sums to zero |

### Contracts

- **Penalty mapping to scikit-learn**: the same as logistic regression,
  `α_sk = α·n` (or `C = 1/(α·n)` before scikit-learn 1.10), built with
  the same `sk_logistic` fixture. scikit-learn's
  multinomial loss with an L2 penalty also has class-centred coefficients
  at its optimum, so `coef_` compares directly. Its intercepts are
  reported centred as well, as the prototype confirmed.
- **Unpenalised fits** need overlapping classes, as for logistic regression;
  with `alpha = 0` only the centred coefficients are unique.
- Probabilities never contain NaN for large logits (shift-invariant
  softmax from `numerics`).

### Dependencies

NumPy; `mlfs.glm.base` (`ExponentialFamily`, `GLM`); `mlfs.core.validation` (`encode_labels`, `lookup_labels`);
`mlfs.core.numerics` (`logsumexp`, `softmax`, `log_softmax`);
`mlfs.core.metrics` (`accuracy_score`). It does not import `logistic.py`.

## Tests

`tests/test_softmax.py`, on the `multi_data` fixture (`n = 500`, `p = 5`,
`K = 4`, overlapping classes) unless stated.

1. **Gradient check.**
   - The family: `Categorical.mean` passes `check_grad` as the gradient of
     `Σ log_partition` at random `η`, and `covariance` matches the
     numerical Jacobian of `mean` row by row.
   - The loss: `nll_objective(Categorical(K), A, Y, alpha)` passes
     `check_grad` at a random `θ` for `alpha` in `{0, 0.1}` and
     `fit_intercept` in `{True, False}`; its gradient,
     reshaped to `(d, K)`, equals notes eq. 2.19 divided by `n`, computed
     column by column; its Hessian matches the numerical Jacobian of the
     gradient to `1e-6`.
2. **Agreement with scikit-learn.** For `alpha` in `{0.01, 1}`, `coef_` and
   `intercept_` from Newton match
   `sklearn.linear_model.LogisticRegression(tol=1e-12, max_iter=10_000)`
   (multinomial is its default for `K > 2`) with the mapped penalty to
   `atol=1e-5`, and `predict_proba` to `atol=1e-6`. For `alpha = 0`,
   `predict_proba` matches to `atol=1e-6` and the centred coefficients to
   `atol=1e-5`. (The prototype agreed to about `1.2e-7`; scikit-learn's
   L-BFGS tolerance, not ours, is the limit.) The same holds with
   `fit_intercept=False`, where `intercept_` is all zeros. GD with line
   search matches to `atol=1e-5`.
3. **Invariants.**
   - **Newton converges in under 10 iterations** for every `alpha` above.
   - **The log-likelihood never decreases**: `loss_history_` is
     non-increasing for Newton and for GD with line search.
   - **Centring**: every row of `theta_` sums to zero over classes (to
     `1e-12`, since `_store` enforces it). The real check bypasses
     `_store`: `optim.Newton(tol=1e-8, ridge=SoftmaxRegression._newton_ridge)`
     run directly on `nll_objective` from the default (centred) start, for
     `alpha` in `{0, 0.01}`, ends with every row of `Θ` summing to zero
     within `1e-6`, so the optimiser did not drift along the null space.
     With `ridge=0` the prototype failed it at `alpha = 0.01`.
   - **Default start.** At the default start (intercepts
     `link(class frequencies)`, slopes zero) the gradient's intercept row
     is zero to `1e-12`.
   - **Shift invariance**: adding the same vector to every column of
     `theta_` leaves `predict_proba` unchanged.
   - **The Hessian's null space**: at a random `θ` with `alpha = 0` the
     Hessian times `v ⊗ 1_K` is zero for random `v`, and its rank is
     `d(K − 1)`.
   - **K = 2 reduces to logistic regression**: on `binary_data`,
     `predict_proba[:, 1]` equals `LogisticRegression().fit(...)
     .predict_mean` to `1e-8`, and `coef_[1] − coef_[0]` equals the
     logistic `coef_`. (The test imports both models; the models do not
     import each other.)
   - **Family identities**: `softmax(link(μ)) = μ` for random
     probability vectors; `Σₖ exp(ηₖ − a(η)) = 1`; `log_partition` is
     finite for logits of `±1000`.
4. **Behaviour.** String labels round-trip through `predict`; `classes_`
   is sorted; one class raises `ValueError`; a label unseen in `fit`
   raises in `score`; `predict_proba` rows sum to 1;
   `predict_log_proba` equals `log(predict_proba)` where the latter is
   finite; `predict` is the argmax of `predict_proba`; inputs are not
   modified; with `p = 600` features and `K = 4` (`d·K` above 2000),
   `solver="newton"` raises `ValueError` and `solver="gd"` fits.

## Code walkthrough

### `Categorical`

```python
sufficient_stat(y) = eye(K)[y]                              # one-hot
log_partition(η)   = logsumexp(η, axis=1)
mean(η)            = softmax(η, axis=1)
covariance(η)      = −einsum("ik,iq->ikq", φ, φ); C[:, k, k] += φ   # diag(φ) − φφᵀ
link(μ)            = log μ − mean(log μ)                    # centred logits
```

`covariance` builds every row's outer product at once and then adds `φ`
on the diagonals by fancy indexing, so there is no loop over examples.
`link` centres the logits, so the default start
`link(class frequencies)` already has intercepts summing to zero; that is
what keeps Newton's iterates centred from the first step.

### `SoftmaxRegression`

- `_newton_ridge = 1e-8` is passed to `optim.Newton`, which adds it to the
  diagonal before the Cholesky factorisation. It damps the null-space
  direction `v ⊗ 1_K` (Hessian eigenvalue 0) to a step of zero, while
  changing a step along any other direction by a relative `1e-8 / λ`.
- `_targets` and `_make_family` mirror logistic regression's, with "at
  least two classes" and `Categorical(len(classes_))`.
- `_store(Θ)` subtracts the row means over classes, writes the centred
  matrix back to `theta_`, and splits it: `coef_ = Θ[1:].T` `(K, p)` and
  `intercept_ = Θ[0]`, or `coef_ = Θ.T` and zero intercepts.
- `predict_log_proba` applies `log_softmax` to the logits, `predict` takes
  the argmax of the logits (no exponentials needed).

### What the tests show

- **scikit-learn agreement.** Newton matches scikit-learn's multinomial
  `LogisticRegression` to about `1e-7` in `coef_` for every `alpha`
  (scikit-learn's L-BFGS tolerance is the limit). For `alpha = 0`,
  scikit-learn's coefficients are compared after centring them.
- **Iterations.** Newton: 7, 6, 3 for `alpha = 0, 0.01, 1`; GD with line
  search: 615, 261, 44.
- **No drift.** Running `optim.Newton` with the ridge directly on
  `nll_objective`, bypassing `_store`, ends with every row of `Θ` summing
  to zero within `1e-6`.
- **The null space.** At a random `θ` the Hessian has rank `d(K − 1)` and
  annihilates `v ⊗ 1_K`, in the row-major order of `θ`, which is
  `np.kron(v, ones(K))`.
- **`K = 2`.** On `binary_data` the probabilities equal logistic
  regression's to `1e-8`, and `coef_[1] − coef_[0]` equals the logistic
  `coef_`.

### Changes from the design

- The `alpha = 0` scikit-learn comparison is part of the same
  parametrised test as the penalised ones, and also checks `coef_` (after
  centring scikit-learn's), not only `predict_proba`.
- `score` rejects an unseen label explicitly before computing accuracy.
- Otherwise as designed.
