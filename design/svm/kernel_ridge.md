# `mlfs/svm/kernel_ridge.py`

Status: Design
Module: 4, kernels and SVM
Derivation: `notes/svm.md` (notes 5.2 LMS with features, 5.3 LMS with
the kernel trick, 5.4 properties of kernels)

## Purpose

Least squares with a kernel, the notes' "LMS with the kernel trick"
(5.3) with a ridge penalty added. The model is `θᵀφ(x)` for a feature map
`φ` that is never formed: by the representer argument of 5.3, `θ` stays
a combination of the training features, `θ = Σᵢ βᵢφ(x⁽ⁱ⁾)` (5.6), so the
model is stored as `β ∈ ℝⁿ` and predicts with

```
θᵀφ(x) = Σᵢ βᵢ K(x⁽ⁱ⁾, x)                          (5.12)
```

The objective is ridge regression in feature space, written in `θ` and
then in `β` (with `K` the `n × n` Gram matrix, `Kᵢⱼ = K(x⁽ⁱ⁾, x⁽ʲ⁾)`):

```
J(θ) = ½ Σᵢ (y⁽ⁱ⁾ − θᵀφ(x⁽ⁱ⁾))² + (λ/2)‖θ‖²
     = ½ ‖y − Kβ‖² + (λ/2) βᵀKβ                    (θ = Σᵢ βᵢφ(x⁽ⁱ⁾))
```

Two solvers, which reach the same `β`:

- **`solver="cholesky"` (default): closed form.** Setting the gradient
  to zero gives `(K + λI)β = y`. `K + λI` is symmetric positive definite
  for `λ > 0` (notes 5.4: `K` is positive semi-definite), so it is solved
  with `core.numerics.cholesky_solve`, never an inverse.
- **`solver="lms"`: the notes' kernelised LMS (5.11).** Batch gradient
  descent on `J(θ)`, carried out on `β`. One step
  `θ := θ − α∇J(θ) = θ + α[Σᵢ (y⁽ⁱ⁾ − θᵀφ(x⁽ⁱ⁾))φ(x⁽ⁱ⁾) − λθ]` becomes,
  after substituting `θ = Σᵢ βᵢφ(x⁽ⁱ⁾)` as in (5.7),

  ```
  β := β + α (y − Kβ − λβ)
  ```

  which is exactly the notes' update `β := β + α(y − Kβ)` (5.11) when
  `λ = 0`. It runs through `core.optim.GradientDescent` with an
  `Objective` whose loss is `J/n` and whose "gradient" is
  `((K + λI)β − y)/n`, the `β`-coordinates of `∇J(θ)/n`. (It is not the
  gradient of `J` with respect to `β`, which is `K` times it; the update
  is gradient descent in `θ`, as in the notes.) Because `J` is
  `θ`-space gradient descent on an `L`-smooth function with
  `L = λ_max(K) + λ`, the loss never increases for `α < 2/L`. The
  default step is `α = 1/L`, computed from the largest eigenvalue of `K`.

The point of the LMS solver is the notes' derivation, not speed: it
converges slowly along small eigenvalues of `K`, and with `λ = 0` its
iterates stopped early act like a ridge penalty. The closed form is what
the tests compare with scikit-learn.

No intercept: the notes' model has none and neither does scikit-learn's
`KernelRidge`. A constant can be absorbed into the kernel (the
polynomial kernel's `coef0`, or a centred `y`).

Callers: the tests; users.

Out of scope: an intercept, sample weights, multi-output `y`,
`kernel="precomputed"`, other kernels than `core.kernels` provides
(though any callable `k(X, Y)` is accepted), and the stochastic
LMS update (the notes' equation 5.4).

## Structures

### Notation

| Code | Notes (ch. 5) | Meaning |
|---|---|---|
| `dual_coef_` | `β` (5.6) | `θ = Σᵢ βᵢφ(x⁽ⁱ⁾)`, `(n,)` |
| `X_fit_` | `x⁽¹⁾..x⁽ⁿ⁾` | Training inputs, needed to predict (5.12) |
| `alpha` | `λ` (ridge penalty, 9.1) | Not the notes' `α` |
| `lr` | `α` (5.11), times `n` | The step, on the averaged loss: notes' `α = lr / n` |
| `gram_` (local) | `K` (5.4, the kernel matrix) | `Kᵢⱼ = K(x⁽ⁱ⁾, x⁽ʲ⁾)` |
| `kernel`, `gamma`, `degree`, `coef0` | `K(x, z)` | `rbf`: `exp(−γ‖x − z‖²)`, the notes' `γ = 1/(2σ²)`; `poly`: `(γxᵀz + c)ᵏ` |
| `predict(X)` | `θᵀφ(x) = Σᵢ βᵢK(x⁽ⁱ⁾, x)` (5.12) | |
| `loss_history_` | `J(θ)/n` per step | LMS solver only |

### Public interface

```python
class KernelRidge:
    def __init__(self, alpha=1.0, kernel="rbf", gamma=None, degree=3, coef0=1.0,
                 solver="cholesky", lr=None, max_iter=10_000, tol=1e-8): ...
    def fit(self, X, y) -> "KernelRidge": ...
    def predict(self, X) -> np.ndarray: ...       # (m,)
    def score(self, X, y) -> float: ...           # R²
```

### Class and function reference

#### `KernelRidge` (class)

Ridge regression in the feature space of a kernel, stored as one
coefficient per training example. Use it for smooth non-linear regression
on up to a few thousand examples (the Gram matrix is `n × n`).

- `__init__(alpha=1.0, kernel="rbf", gamma=None, degree=3, coef0=1.0,
  solver="cholesky", lr=None, max_iter=10_000, tol=1e-8)`: `alpha` is
  `λ ≥ 0`. `kernel` is `"linear"`, `"poly"`, `"rbf"` or a callable
  `k(X, Y)`; `gamma`, `degree`, `coef0` are passed only to the kernels
  that take them, through `svm.base.kernel_function` (`gamma = None` means `core.kernels`' default `1/p`).
  `solver` is `"cholesky"` or `"lms"`; `lr`, `max_iter`, `tol` are used
  only by `"lms"` (`lr = None` picks `n / (λ_max(K) + λ)`, the notes'
  `α = 1/L`; `tol` is on the norm of the averaged gradient). Raises
  `ValueError` for a negative `alpha` or an unknown kernel or solver.
- `fit(X, y)`: checks `X`, `y` (`core.validation.check_Xy`), builds the
  Gram matrix, solves for `β`, stores `dual_coef_`, `X_fit_`,
  `n_features_in_`, and for `"lms"` also `loss_history_`, `n_iter_`,
  `converged_`. With `"cholesky"` and `alpha = 0` and a singular `K`
  (for example the linear kernel with `n > p`) it raises `ValueError`
  suggesting `alpha > 0` or `solver="lms"`. Returns `self`.
- `predict(X)`: `K(X, X_fit_) @ dual_coef_`, shape `(m,)`.
- `score(X, y)`: `R²` of `predict` (`core.metrics.r2_score`).

#### Internal helpers

| Helper | What it does |
|---|---|
| `KernelRidge._solve_cholesky(K, y)` | `cholesky_solve(K, y, jitter=alpha)` (the jitter is exactly `+λI`), turning `LinAlgError` into the `ValueError` above |
| `KernelRidge._solve_lms(K, y)` | Builds the `Objective` above and runs `GradientDescent(lr, max_iter, tol)` from `β = 0` |
| `KernelRidge._check_fitted()` | `RuntimeError` before `fit` |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `dual_coef_` | `(n,)` float | `β` |
| `X_fit_` | `(n, p)` float | A copy of the training inputs |
| `n_features_in_` | int | `p` |
| `loss_history_` | `(n_iter_ + 1,)` float | `"lms"` only: `J/n` at `β = 0` and after each step |
| `n_iter_`, `converged_` | int, bool | `"lms"` only |

### Contracts

- Same objective as scikit-learn's `KernelRidge` (which writes it as
  `‖y − Kβ‖² + αβᵀKβ`, twice ours), so `alpha` means the same on both
  sides and `dual_coef_` compares directly.
- `alpha` scales with a summed loss, like `linear.Ridge`: on the averaged
  loss `J/n` the penalty is `alpha / n`.
- `X` and `y` are copied; the Gram matrix is not kept after `fit`.
- The LMS loss history never increases when `lr ≤ 2n / (λ_max(K) + λ)`.

### Dependencies

NumPy; `mlfs.svm.base` (`kernel_function` only); `mlfs.core.numerics`
(`cholesky_solve`); `mlfs.core.optim` (`Objective`, `GradientDescent`);
`mlfs.core.validation` (`check_X`, `check_Xy`); `mlfs.core.metrics`
(`r2_score`). It uses only the kernel helper of `svm/base.py`, not
the classifier base, and imports no other model file.

## Tests

`tests/test_kernel_ridge.py`, on a 1-d noisy sine (`n = 80`) and a
5-feature regression set.

1. **Gradient check.** With the degree-2 polynomial kernel, whose feature
   map the notes write out (5.4: all `xᵢxⱼ`, `√(2c)xᵢ` and `c`), the
   `β`-coordinates of the LMS step, mapped to `θ` by `Φᵀ`, equal the
   numerical gradient of `J(θ)/n` at `θ = Φᵀβ` to `1e-7` relative error,
   for `λ ∈ {0, 0.5}`. This ties the update to the `θ`-space gradient of
   5.3.
2. **Agreement with scikit-learn.** `KernelRidge` (closed form) against
   `sklearn.kernel_ridge.KernelRidge` for the linear, polynomial and RBF
   kernels and `alpha ∈ {0.1, 1}`: `dual_coef_` and `predict` to `1e-8`.
3. **Invariants.**
   - **Feature map.** With the degree-2 polynomial kernel,
     `predict` equals `linear.Ridge(alpha, fit_intercept=False)` fitted on
     the explicit features `φ(x)` to `1e-8` (5.3: the kernel model is the
     linear model in feature space; a test-time import only).
   - **The Gram matrix is PSD** (5.4): see `tests/test_svm_gram.py`.
   - **LMS reaches the closed form.** `solver="lms"` with the default
     step converges to the Cholesky `β` to `1e-6` (relative) for
     `alpha = 0.5`, and its `loss_history_` never increases.
   - **LMS with `λ = 0`** (the notes' 5.11 exactly) reduces the training
     residual monotonically, and its loss after `t` steps is above the
     `λ = 0` least-squares minimum.
4. **Behaviour.** `alpha = 0` with the linear kernel and `n > p` raises
   `ValueError` mentioning `alpha`; negative `alpha`, an unknown kernel or
   solver raise; a callable kernel works; `predict` before `fit` raises
   `RuntimeError`; inputs are not modified.

## Code walkthrough

*Added after implementation.*
