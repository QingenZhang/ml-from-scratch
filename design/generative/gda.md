# `mlfs/generative/gda.py`

Status: Walkthrough done
Module: 3, generative classifiers
Derivation: `notes/generative.md` (notes 4.1: 4.1.1 the multivariate
normal, 4.1.2 the GDA model and its MLE, 4.1.3 GDA and logistic
regression)

## Purpose

Gaussian discriminant analysis: model each class as a multivariate
normal, `x | y = k ~ N(μₖ, Σₖ)`, fit by closed-form maximum likelihood,
and classify with Bayes' rule (`base.GenerativeClassifier`). Two models:

- **`LDA`** (linear discriminant analysis): one covariance `Σ` shared by
  all classes. This is the notes' GDA model (4.1.2). Its log-posterior
  odds are **linear** in `x`, so for two classes `p(y = 1 | x)` is a
  logistic function `1 / (1 + exp(−θᵀx))` (4.1.3) with
  `θ = Σ⁻¹(μ₁ − μ₀)` and `θ₀ = −½(μ₁ᵀΣ⁻¹μ₁ − μ₀ᵀΣ⁻¹μ₀) + log(φ / (1 − φ))`.
- **`QDA`** (quadratic discriminant analysis): one covariance `Σₖ` per
  class. Not in the notes' text, but the same MLE applied class by class;
  the `xᵀΣₖ⁻¹x` terms no longer cancel, so the boundary is quadratic.
  It is here as the contrast that makes "LDA is linear" a testable claim.

The notes' MLE (4.1.2), generalised from `{0, 1}` to `K` classes:

```
πₖ = (1/n) Σᵢ 1{y⁽ⁱ⁾ = k}                              (the notes' φ when K = 2)
μₖ = Σᵢ 1{y⁽ⁱ⁾ = k} x⁽ⁱ⁾ / Σᵢ 1{y⁽ⁱ⁾ = k}
Σ  = (1/n) Σᵢ (x⁽ⁱ⁾ − μ_{y⁽ⁱ⁾})(x⁽ⁱ⁾ − μ_{y⁽ⁱ⁾})ᵀ          (LDA: pooled, divided by n)
Σₖ = Σᵢ 1{y⁽ⁱ⁾ = k}(x⁽ⁱ⁾ − μₖ)(x⁽ⁱ⁾ − μₖ)ᵀ / nₖ            (QDA: per class, divided by nₖ)
```

Both covariances are the biased MLE (divide by `n` or `nₖ`), as in the
notes, not the unbiased `n − K` or `nₖ − 1`.

**Log space and no inverses.** Every density is evaluated as a log, from
the Cholesky factor `Σ = LLᵀ` (`core.numerics.cholesky`):

```
log N(x; μ, Σ) = −½‖L⁻¹(x − μ)‖² − Σⱼ log Lⱼⱼ − (p/2) log 2π
```

`L⁻¹(x − μ)` is a triangular solve (`core.numerics.solve_triangular`),
vectorised over all `n` rows; `log|Σ| = 2 Σⱼ log Lⱼⱼ`. `Σ⁻¹` is never
formed.

**Regularisation (optional, off by default).** With fewer examples than
features (or collinear features) the MLE covariance is singular and the
Cholesky factorisation fails. Each model has one knob, defined as in
scikit-learn so the tests can compare:

- `LDA(shrinkage=s)`, `0 ≤ s ≤ 1`: `Σ ← (1 − s)Σ + s·(tr Σ / p)·I`, a
  blend with a multiple of the identity of the same average variance
  (scikit-learn's `solver="lsqr"` with a float `shrinkage`).
- `QDA(reg_param=r)`, `0 ≤ r ≤ 1`: `Σₖ ← (1 − r)Σₖ + r·I`
  (scikit-learn's `reg_param`).

If the (regularised) covariance is still not positive definite, `fit`
raises `ValueError` naming the knob to turn.

Callers: the tests; the Module 3 experiment
(`experiments/generative_learning_curve.py`), which compares `LDA` with
`glm.LogisticRegression`.

Out of scope: dimensionality reduction (`transform`, the Fisher
projection), Ledoit-Wolf automatic shrinkage, the SVD and eigen solvers,
tied-diagonal covariances (that is Gaussian naive Bayes).

## Structures

### Notation

| Code | Notes (4.1) | Meaning |
|---|---|---|
| `priors_[1]` (`K = 2`) | `φ` | `p(y = 1)` |
| `means_[k]` | `μₖ` (`μ₀`, `μ₁`) | Class mean, `(p,)` |
| `LDA.covariance_` | `Σ` | Shared covariance, `(p, p)` |
| `QDA.covariance_[k]` | `Σₖ` (not in the notes) | Class covariance |
| `p` | `d` | Number of features |
| `LDA.coef_[k]`, `LDA.intercept_[k]` | (none) | `Σ⁻¹μₖ` and `−½μₖᵀΣ⁻¹μₖ + log πₖ`: class `k`'s linear score |
| `LDA.decision_function(X)` for `K = 2` | `θᵀx` (4.1.3, with `x₀ = 1`) | Log-odds `log p(y=1\|x)/p(y=0\|x)` |
| `coef_[1] − coef_[0]`, `intercept_[1] − intercept_[0]` | `θ₁..θ_d`, `θ₀` | The logistic parameters that GDA implies |
| `_chol` | `L` with `Σ = LLᵀ` | Cholesky factor |

### Public interface

```python
class LDA(GenerativeClassifier):
    def __init__(self, priors=None, shrinkage=None): ...
    # inherited: fit, predict_joint_log_proba, predict_log_proba,
    #            predict_proba, predict, score, log_likelihood
    def decision_function(self, X) -> np.ndarray: ...   # (n,) if K = 2 else (n, K)

class QDA(GenerativeClassifier):
    def __init__(self, priors=None, reg_param=0.0): ...
    # inherited as above
    def decision_function(self, X) -> np.ndarray: ...   # (n,) if K = 2 else (n, K)
```

### Class and function reference

#### `LDA` (class)

Gaussian discriminant analysis with one covariance shared by every class:
the notes' GDA model. Use it for continuous features when the classes
look like shifted copies of one Gaussian; its boundary between any two
classes is a hyperplane.

- `__init__(priors=None, shrinkage=None)`: `priors` as in the base;
  `shrinkage` `None` (the plain MLE, same as `0`) or a float in `[0, 1]`.
  Raises `ValueError` for a shrinkage outside `[0, 1]`.
- `fit(X, y)` (inherited; the hook below does the work): stores
  `means_`, `covariance_`, `coef_` and `intercept_`. Raises
  `ValueError` if `covariance_` is not positive definite (fewer than
  `p + K` examples, or collinear features), suggesting `shrinkage`.
- `decision_function(X)`: the linear scores `X coef_ᵀ + intercept_`,
  `(n, K)`; for `K = 2`, the log-odds `score₁ − score₀`, `(n,)`, which
  is the notes' `θᵀx`. These differ from the joint log-likelihood only by
  a term that is the same for every class, so they give the same
  posterior and the same `predict`. Same convention as scikit-learn.
- Inherited prediction methods: `predict_joint_log_proba` is the full
  Gaussian joint log-likelihood (including the `−½xᵀΣ⁻¹x`,
  `−½log|Σ|` and `−(p/2)log 2π` terms that are equal across classes),
  so `log_likelihood` is the true `ℓ/n`.

#### `QDA` (class)

Gaussian discriminant analysis with one covariance per class. Use it when
classes differ in spread or orientation; it has `K` times as many
covariance parameters and so needs more data per class.

- `__init__(priors=None, reg_param=0.0)`: `reg_param` in `[0, 1]`;
  `ValueError` outside.
- `fit(X, y)` (inherited): stores `means_` `(K, p)` and `covariance_`
  `(K, p, p)`. Raises `ValueError` naming the class if its covariance is
  not positive definite (at most `p` examples in that class, or collinear
  features), suggesting `reg_param`.
- `decision_function(X)`: the joint log-likelihood `(n, K)`, or the
  log-odds `(n,)` for `K = 2`. Quadratic in `x`.
- Inherited prediction methods, with `predict_joint_log_proba` built from
  each class's own Gaussian.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_gaussian_log_density(X, mean, chol)` | `log N(xᵢ; μ, LLᵀ)` for every row of `X`, `(n,)`, from one triangular solve and the diagonal of `L` |
| `_factor(S, what, hint)` | `core.numerics.cholesky(S)`, turning `LinAlgError`, or a pivot with `Lⱼⱼ² ≤ 1e-12·max Sⱼⱼ`, into a `ValueError` that names `what` (the covariance and, for QDA, the class) and `hint` (the knob to turn) |
| `_class_means(X, idx, K)` | `(K, p)` class means, computed with one `np.add.at` (no loop over examples) and divided by the class counts |
| `LDA._fit_conditional(X, idx)` | Class means, pooled covariance `(X − M[idx])ᵀ(X − M[idx]) / n`, shrinkage, Cholesky, then `coef_ = (Σ⁻¹Mᵀ)ᵀ` (one `cho_solve` with `K` right-hand sides) and `intercept_ = −½ Σⱼ coef_ ⊙ M + log π` |
| `LDA._conditional_log_likelihood(X)` | `X coef_ᵀ − ½ Σⱼ coef_ ⊙ M` plus the shared `−½‖L⁻¹x‖² − log\|L\| − (p/2)log 2π` per row |
| `QDA._fit_conditional(X, idx)` | Class means, then for each class (a loop over `K`, not over examples) the MLE covariance, `reg_param`, and its Cholesky factor and log-determinant |
| `QDA._conditional_log_likelihood(X)` | `_gaussian_log_density` for each class, stacked to `(n, K)` |

### Classes and data structures

Fitted attributes, beyond the base's `classes_`, `class_count_`,
`priors_`, `n_features_in_`:

| Model | Field | Type | Meaning |
|---|---|---|---|
| both | `means_` | `(K, p)` float | `μₖ` |
| `LDA` | `covariance_` | `(p, p)` float | `Σ` after shrinkage; symmetric positive definite |
| `LDA` | `coef_` | `(K, p)` float | Row `k` is `Σ⁻¹μₖ` |
| `LDA` | `intercept_` | `(K,)` float | `−½μₖᵀΣ⁻¹μₖ + log πₖ` |
| `LDA` | `_chol` | `(p, p)` float | `L`, lower triangular, `LLᵀ = covariance_` |
| `QDA` | `covariance_` | `(K, p, p)` float | `Σₖ` after `reg_param` |
| `QDA` | `_chol` | `(K, p, p)` float | `Lₖ` |

### Contracts

- Covariances are MLEs (divided by `n` or `nₖ`), then regularised.
- Densities are evaluated in log space through a Cholesky factor; no
  `inv` or `det` call anywhere.
- `LDA.coef_`, `LDA.intercept_` and `decision_function` have
  scikit-learn's shapes and meaning, so they compare directly with
  `LinearDiscriminantAnalysis(solver="lsqr")`.
- With `priors` given, `intercept_` uses those priors; the means and
  covariances are still the per-class MLEs.

### Dependencies

NumPy; `mlfs.generative.base` (`GenerativeClassifier`);
`mlfs.core.numerics` (`cholesky`, `cho_solve`, `solve_triangular`).
It does not import `naive_bayes.py` or any other model package.

## Tests

`tests/test_gda.py`. Data: the fixtures `gauss2_data` (`K = 2`, `p = 4`,
`n = 400`, shared covariance) and `gauss3_data` (`K = 3`, `p = 4`,
`n = 600`, a different covariance per class), added to
`tests/conftest.py`.

1. **Gradient check (stationarity of the MLE).** A closed-form fit has no
   gradient to check against, so the check is that the fitted parameters
   are a stationary point of the log-likelihood: the central-difference
   gradient of `ℓ/n` with respect to every entry of `μₖ` and every entry of
   a symmetric perturbation of `Σ` (or `Σₖ`) is below `1e-7`, for `LDA`
   and `QDA`. The prior is checked through its softmax parameterisation
   (so it stays on the simplex). The log-likelihood here is computed in
   the test from `scipy.stats.multivariate_normal`, independently of the
   model's own code.
2. **Agreement with scikit-learn.**
   - `LDA` against `LinearDiscriminantAnalysis(solver="lsqr",
     store_covariance=True)`, for `K = 2` and `K = 3` and `shrinkage` in
     `{None, 0.3}`: `priors_`, `means_`, `covariance_`, `coef_`,
     `intercept_`, `decision_function` and `predict_proba` to `1e-10`
     (closed forms on both sides, so only round-off differs).
   - `QDA` against `QuadraticDiscriminantAnalysis(store_covariance=True)`
     with `reg_param` in `{0, 0.1}`: `means_`, `priors_` to `1e-12`;
     `predict_proba` and `predict_log_proba` to `1e-10`. scikit-learn
     divided `Σₖ` by `nₖ − 1` in older versions; a probe fixture checks
     which convention the installed version uses and skips with that
     reason if it is not the MLE.
   - The joint log-likelihood of both models equals
     `scipy.stats.multivariate_normal.logpdf` plus `log πₖ` to `1e-10`.
3. **Invariants.**
   - **LDA's boundary is linear.** For `K = 2`, `decision_function` on
     random points is fitted exactly (residual below `1e-10`) by an affine
     function; `predict_proba[:, 1] = sigmoid(decision_function)`; and
     `coef_[1] − coef_[0]` equals `Σ⁻¹(μ₁ − μ₀)` computed with
     `np.linalg.solve` (notes 4.1.3).
   - **QDA's is not.** On `gauss3_data` the same affine fit of QDA's
     pairwise log-odds leaves a residual above `0.1`.
   - **QDA with equal covariances is LDA.** Fitting QDA to data whose
     class covariances are forced equal (each class centred, then the
     same whitening applied) gives the same `predict_proba` as LDA to
     `1e-8`.
   - **GDA implies logistic regression.** On `n = 20 000` draws from
     `gauss2_data`'s model, LDA's implied `θ` matches
     `glm.LogisticRegression`'s fitted `θ` to `0.1` (both estimate the
     same true `θ`; this is the 4.1.3 claim, a test-time import only).
   - **Shrinkage 1** gives `covariance_ = (tr Σ / p)·I` exactly.
   - **Translation**: adding a constant vector to every `x` shifts
     `means_`, leaves `covariance_` and `predict_proba` unchanged.
4. **Behaviour.** A duplicated feature makes LDA raise `ValueError`
   mentioning `shrinkage`, and fits with `shrinkage=0.1`; a class with
   `p` examples makes QDA raise mentioning `reg_param` and the class;
   shrinkage or `reg_param` outside `[0, 1]` raises; string labels
   round-trip; inputs are not modified.

## Code walkthrough

### Helpers

- `_class_means(X, idx, K)`: `np.add.at(sums, idx, X)` adds each row into
  its class's slot (unbuffered, so repeated indices accumulate), then
  divides by `np.bincount`. This is the notes' `μₖ`.
- `_gaussian_log_density(X, mean, chol)`:
  ```python
  Z = solve_triangular(L, (X − μ).T)        # (p, n): L⁻¹(x − μ), all rows at once
  −½ Σ Z² − Σ log diag(L) − (p/2) log 2π
  ```
  `‖L⁻¹(x − μ)‖² = (x − μ)ᵀΣ⁻¹(x − μ)` because `Σ⁻¹ = L⁻ᵀL⁻¹`, and
  `½ log|Σ| = Σⱼ log Lⱼⱼ`. The triangular solve loops over the `p` rows of
  `L`, vectorised over all `n` examples.
- `_factor(S, what, hint)`: `core.numerics.cholesky`, plus a pivot check.
  `np.linalg.cholesky` does **not** fail on an exactly singular
  covariance when round-off leaves a tiny positive pivot: with a
  duplicated feature, QDA's factor had a last pivot of `1.5e-8`
  (`√eps`), and the model would have silently used a nearly infinite
  `Σ⁻¹`. So `min Lⱼⱼ² ≤ 1e-12 · max Sⱼⱼ` also counts as singular, and
  both cases raise `ValueError` naming the covariance and the knob.

### `LDA`

```python
M = _class_means(X, idx, K)
R = X − M[idx]                    # x⁽ⁱ⁾ − μ_{y⁽ⁱ⁾}
S = RᵀR / n                       # the notes' Σ
S = (1 − s)S + s(tr S / p)I       # only with shrinkage
L = _factor(S, ...)
coef_      = cho_solve(L, Mᵀ).T   # row k: Σ⁻¹μₖ, K right-hand sides in one solve
intercept_ = −½ Σⱼ coef_ ⊙ M + log π
```

`Σⱼ coef_ ⊙ M` row by row is `μₖᵀΣ⁻¹μₖ`. `_conditional_log_likelihood`
splits `log N(x; μₖ, Σ)` into the class-specific part
`xᵀΣ⁻¹μₖ − ½μₖᵀΣ⁻¹μₖ` (a matrix product with `coef_`) and the part shared
by every class, `log N(x; 0, Σ)`, from `_gaussian_log_density` once.
`decision_function` returns `X coef_ᵀ + intercept_`, or for `K = 2` the
difference of its two columns: the shared part cancels there, which is
why the log-odds are linear (notes 4.1.3).

### `QDA`

The same means, then a loop over the `K` classes (not over examples):
`Rₖ = X[idx == k] − μₖ`, `Σₖ = RₖᵀRₖ / nₖ`, `reg_param`, and one Cholesky
factor per class. `_conditional_log_likelihood` stacks
`_gaussian_log_density` per class; nothing cancels between classes, so
the `−½xᵀΣₖ⁻¹x` terms make the boundary quadratic. `decision_function`
is the joint log-likelihood (or its two-class difference).

### What the tests show

- `LDA` matches `LinearDiscriminantAnalysis(solver="lsqr")` on every
  attribute and `predict_proba` to about `1e-12`, with and without
  shrinkage, for 2 and 3 classes; `QDA` matches
  `QuadraticDiscriminantAnalysis` (1.10, which uses the MLE) to about
  `1e-12` in probabilities, with and without `reg_param`.
- **Stationarity.** The numerical gradient of `ℓ/n` (computed with scipy,
  not this file) at the fitted means, covariance entries and prior logits
  is below `1e-9` (about `9e-10` for QDA). Replacing LDA's `Σ` with the unbiased `n/(n − K)·Σ`
  raises it to `4e-3`, so the check does tell the two estimators apart.
- The `K = 2` log-odds are affine to `1e-10`, `coef_[1] − coef_[0]` is
  `Σ⁻¹(μ₁ − μ₀)`, and on 20 000 Gaussian draws LDA's implied `θ` agrees
  with `glm.LogisticRegression`'s to within `0.1`.
- QDA on data whose class covariances are exactly equal gives LDA's
  probabilities to `1e-8`.

### Changes from the design

- **Pivot check in `_factor`** (above): the design assumed a failed
  Cholesky factorisation would catch singular covariances; it does not
  always. `_factor` gained a `hint` argument so the message reads "…
  is not positive definite (too few examples or collinear features); try
  shrinkage > 0".
- scikit-learn 1.10's QDA uses the MLE covariance, so the planned probe
  fixture (`sk_qda_is_mle` in `tests/conftest.py`) finds no difference
  today; it stays to skip the comparison on older versions.
- The maximum check (`test_lda_mle_is_a_maximum`: random perturbations of
  `μ` and `Σ` lower `ℓ/n`) was added next to the stationarity check.
