# `mlfs/svm/base.py`

Status: Walkthrough done
Module: 4, kernels and SVM
Derivation: `notes/svm.md` (notes 6.2: the `y ∈ {−1, 1}` notation and
`h(x) = g(wᵀx + b)`; 6.7: the soft-margin primal)

## Purpose

Module 4 has two classifiers, the linear SVM fitted in the primal by
Pegasos (`pegasos.py`) and the kernel SVM fitted in the dual by SMO
(`smo.py`). They share the parts of an SVM that are not the optimiser:

- **Labels.** The notes switch to `y ∈ {−1, 1}` for SVMs (6.2). Users
  pass any two labels; the base sorts them, maps `classes_[0]` to `−1`
  and `classes_[1]` to `+1`, and maps predictions back. This is
  scikit-learn's convention, so `decision_function > 0` means
  `classes_[1]` on both sides.
- **Prediction from a score.** Both models produce a real score
  `f(x) = wᵀx + b` (6.2), either directly (Pegasos) or through the kernel
  expansion `Σᵢ αᵢy⁽ⁱ⁾K(x⁽ⁱ⁾, x) + b` (6.15). `predict` is the
  notes' `g(f(x))`, the sign of the score, mapped back to the user's
  labels. (The notes' `g(0) = 1`; here a score of exactly 0 goes to
  `classes_[0]`, as in scikit-learn. It only matters on a tie.)
- **The hinge objective.** The soft-margin primal of 6.7,
  `½‖w‖² + C Σᵢ ξᵢ` with `ξᵢ = max(0, 1 − y⁽ⁱ⁾(wᵀx⁽ⁱ⁾ + b))`, rescaled by
  `1/(nC)` is the averaged objective Pegasos minimises,
  `(λ/2)‖w‖² + (1/n) Σᵢ max(0, 1 − y⁽ⁱ⁾(wᵀx⁽ⁱ⁾ + b))` with `λ = 1/(nC)`.
  `hinge_objective` computes it with a subgradient, so Pegasos uses it for
  its steps and the tests use it to compare Pegasos with SMO and
  scikit-learn on the same scale.

- **Kernel parameters.** Both kernel models (`KernelRidge`, `SVC`) take
  `kernel, gamma, degree, coef0` in scikit-learn's style and must pass
  each kernel only the parameters it accepts. `kernel_function` does that
  once, on top of `core.kernels.make_kernel`.

Kernel ridge regression (`kernel_ridge.py`) is a regressor; it uses
`kernel_function` and nothing else from here.

Callers: `pegasos.py`, `smo.py`, the tests, and the Module 4 experiment
through the models.

Out of scope: multiclass (one-vs-one or one-vs-rest wrappers; both
models raise on more than two classes), sample or class weights,
probability estimates (Platt scaling).

## Structures

### Notation

| Code | Notes (ch. 6) | Meaning |
|---|---|---|
| `classes_[0]`, `classes_[1]` | `y = −1`, `y = +1` | The two labels, sorted |
| `_encode(y)` result | `y⁽ⁱ⁾ ∈ {−1, 1}` | Labels as the notes write them |
| `decision_function(X)` | `wᵀx + b` (6.2), or `Σᵢ αᵢy⁽ⁱ⁾⟨x⁽ⁱ⁾, x⟩ + b` (6.15) | The score; its sign is the prediction |
| `coef_`, `intercept_` | `w`, `b` | The notes write `b` separately from `w` for SVMs (no `x₀ = 1`) |
| `hinge_objective(..., alpha)` | `(1/(nC)) · [½‖w‖² + C Σᵢ ξᵢ]` (6.7) | Averaged primal, `alpha = λ = 1/(nC)` |
| `margins` | functional margins `γ̂⁽ⁱ⁾ = y⁽ⁱ⁾(wᵀx⁽ⁱ⁾ + b)` (6.3) | |

### Public interface

```python
class MarginClassifier:
    def decision_function(self, X) -> np.ndarray: ...   # (n,), subclass
    def predict(self, X) -> np.ndarray: ...             # (n,) labels
    def score(self, X, y) -> float: ...                 # accuracy

def hinge_objective(X, y, w, b, alpha) -> tuple[float, np.ndarray, float]
def kernel_function(kernel="rbf", gamma=None, degree=3, coef0=1.0) -> Callable
```

### Class and function reference

#### `MarginClassifier` (class)

The base of the two binary SVMs: everything about labels and prediction
that does not depend on how `f(x)` was fitted. Not used directly. A
subclass calls `_encode(y)` in its `fit` and implements
`_decision(X)` on a checked `X`.

- `decision_function(X)`: `(n,)` scores `f(x⁽ⁱ⁾)`. Checks the model is
  fitted and `X` has `n_features_in_` columns, then calls the subclass's
  `_decision`. Positive means `classes_[1]`.
- `predict(X)`: `classes_[1]` where `decision_function(X) > 0`, else
  `classes_[0]` (so a score of exactly 0 goes to `classes_[0]`, as in
  scikit-learn).
- `score(X, y)`: accuracy of `predict`; a label not seen in `fit` raises
  `ValueError` (through `core.validation.lookup_labels`).

#### `hinge_objective(X, y, w, b, alpha)`

The averaged soft-margin primal and one subgradient of it:

```
J(w, b) = (alpha/2)‖w‖² + (1/n) Σᵢ max(0, 1 − yᵢ(wᵀxᵢ + b))
∂J/∂w   = alpha·w − (1/n) Σ_{i: yᵢ(wᵀxᵢ+b) < 1} yᵢxᵢ
∂J/∂b   =         − (1/n) Σ_{i: yᵢ(wᵀxᵢ+b) < 1} yᵢ
```

At a kink (a margin of exactly 1) the hinge term contributes 0, which is
a valid subgradient. Pegasos calls it on a minibatch; the tests call it on
the full training set. `b` is not penalised (the notes' 6.7 penalises
only `‖w‖²`).

- **Arguments:** `X` `(n, p)` float; `y` `(n,)` in `{−1, 1}`; `w` `(p,)`;
  `b` float; `alpha` `≥ 0`, the penalty `λ`. No input checks (a hot
  path); callers pass checked arrays.
- **Returns:** `(J, grad_w, grad_b)`: a float, a `(p,)` array and a float.

#### `kernel_function(kernel="rbf", gamma=None, degree=3, coef0=1.0)`

Returns `k(X, Y=None) -> (n, m)` Gram matrices, built with
`core.kernels.make_kernel` and binding only the parameters that kernel
takes: `"linear"` none, `"rbf"` `gamma`, `"poly"` (or `"polynomial"`)
`gamma`, `degree`, `coef0`. A callable `k(X, Y)` is returned as it is.
`gamma = None` keeps `core.kernels`' default `1/p`.

- **Arguments:** as above; the defaults are `core.kernels`' (`coef0 = 1`,
  the notes' `c` in `(xᵀz + c)ᵏ`, where scikit-learn's `SVC` uses 0).
- **Returns:** a callable.
- **Raises:** `ValueError` for an unknown kernel name, a non-positive
  `gamma` or a bad `degree` (from `core.kernels`, when the kernel is
  first called for `gamma` and `degree`; the name is checked at once).

#### Internal helpers

| Helper | What it does |
|---|---|
| `MarginClassifier._encode(y, n_rows)` | `encode_labels(y)`; checks length `n_rows` and exactly two classes (`ValueError` otherwise, naming multiclass as out of scope); sets `classes_`; returns `y` as `−1.0 / +1.0` floats |
| `MarginClassifier._check_fitted()` | `RuntimeError` if `classes_` is not set |
| `MarginClassifier._prepare(X)` | `_check_fitted`, then `check_X(X, n_features=n_features_in_)` |
| `MarginClassifier._decision(X)` | Subclass hook: `(n,)` scores for an already-checked `X` |

### Classes and data structures

Fitted attributes set through the base:

| Field | Type | Meaning |
|---|---|---|
| `classes_` | `(2,)` | The two labels, sorted; dtype kept |
| `n_features_in_` | int | `p` (set by the subclass's `fit`) |

### Contracts

- Exactly two classes; one class or three raise `ValueError`.
- `−1 ↔ classes_[0]`, `+1 ↔ classes_[1]`; a zero score predicts
  `classes_[0]`.
- `hinge_objective` is an average over the rows it is given, with the
  penalty `alpha` on that average, the repo's convention for `optim`-style
  losses. The SVM's `C` relates as `alpha = 1/(nC)`.
- Inputs are never modified.

### Dependencies

NumPy; `mlfs.core.validation` (`check_X`, `encode_labels`,
`lookup_labels`); `mlfs.core.metrics` (`accuracy_score`);
`mlfs.core.kernels` (`make_kernel`). Used by `pegasos.py`, `smo.py` and
(for `kernel_function` only) `kernel_ridge.py`. It imports no other model package, and
`pegasos.py` and `smo.py` do not import each other.

## Tests

`tests/test_svm_base.py` (`base.py` now exists in four packages, so the
package-prefixed rule applies), with a tiny subclass whose score is a
fixed linear function:

1. **Gradient check.** At random `(w, b)` where no margin is within
   `1e-3` of 1, the subgradient of `hinge_objective` matches the
   central-difference gradient (`core.gradcheck.check_grad`) to `1e-7`
   relative error, in `w` and in `b`, with and without `alpha`.
2. **Hinge by hand.** On four points with margins `−1, 0, 1, 2` the
   objective is `(2 + 1 + 0 + 0)/4 + (alpha/2)‖w‖²`, and the point at the
   kink contributes nothing to the subgradient.
3. **Scale to `C`.** For any `(w, b)`, `hinge_objective` with
   `alpha = 1/(nC)` times `nC` equals `½‖w‖² + C Σᵢ ξᵢ` (6.7).
4. **Labels.** Labels `{"no", "yes"}` map to `−1, +1` in sorted order;
   `predict` returns the original labels, with a zero score going to
   `classes_[0]`; one class and three classes raise `ValueError`;
   mismatched lengths raise.
5. **Kernels.** `kernel_function("rbf", gamma=0.3)` equals
   `core.kernels.rbf_kernel(X, gamma=0.3)`; `"linear"` ignores `gamma`
   and `coef0` instead of failing; `"poly"` binds all three; a callable
   comes back unchanged; an unknown name raises `ValueError`.
6. **Behaviour.** `predict` before `fit` raises `RuntimeError`; a wrong
   feature count raises `ValueError`; an unseen label in `score` raises.

## Code walkthrough

### `kernel_function`

```python
if callable(kernel): return kernel
given = {"gamma": gamma, "degree": degree, "coef0": coef0}
return make_kernel(kernel, **{name: given[name] for name in _KERNEL_PARAMS[kernel]})
```

`_KERNEL_PARAMS` lists the keyword arguments each `core.kernels` function
accepts, so `"linear"` gets none (passing `gamma` to `linear_kernel`
would be a `TypeError`) and the models can store all four
scikit-learn-style arguments without caring which kernel is in use. An
unknown name fails here, at construction time in the models, rather than
at the first `fit`.

### `hinge_objective`

```python
margins = y * (X @ w + b)              # functional margins (6.3)
active  = margins < 1.0                # examples with positive hinge loss
J       = ½·alpha·w·w + Σ(1 − margins[active]) / n
grad_w  = alpha·w − (y[active] @ X[active]) / n
grad_b  = −Σ y[active] / n
```

One pass, no loop over examples. `active` is a strict `<`, which is what
puts the kink (margin exactly 1) on the zero side of the subgradient.
`y[active] @ X[active]` is `Σ yᵢxᵢ` over the active rows as a single
matrix-vector product.

### `MarginClassifier`

- `_encode(y, n_rows)` uses `core.validation.encode_labels`, so
  `classes_` is sorted, and returns `np.where(idx == 1, 1.0, -1.0)`: the
  notes' `y⁽ⁱ⁾ ∈ {−1, 1}`.
- `decision_function` is `_decision(_prepare(X))`; `_prepare` checks the
  model is fitted and the width of `X`.
- `predict` computes the scores first and only then indexes `classes_`,
  so an unfitted model raises `RuntimeError` (the behaviour test caught
  the first version, which indexed `classes_` first and raised
  `AttributeError`: the same slip as Module 3's base). `scores > 0` makes
  a tie go to `classes_[0]`.
- `score` runs `lookup_labels` before predicting so an unseen label
  raises instead of counting as an error.

### Changes from the design

- `predict` evaluates the scores before touching `classes_` (above).
- Otherwise as designed. `kernel_function` was moved here during the
  design review rather than being duplicated in `kernel_ridge.py` and
  `smo.py`.
