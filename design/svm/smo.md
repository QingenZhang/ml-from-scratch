# `mlfs/svm/smo.py`

Status: Walkthrough done
Module: 4, kernels and SVM
Derivation: `notes/svm.md` (notes 6.5 Lagrange duality and KKT, 6.6 the
dual, 6.7 the soft margin and its KKT conditions 6.16–6.18, 6.8 SMO;
Platt, "Sequential Minimal Optimization", 1998, for the `b` update and
the details the notes leave out; Keerthi et al., "Improvements to Platt's
SMO algorithm", 2001, for the maximal-violating-pair rule)

## Purpose

The kernel soft-margin SVM, fitted by solving the dual (6.19–6.21) with
SMO:

```
max_α  W(α) = Σᵢ αᵢ − ½ Σᵢⱼ y⁽ⁱ⁾y⁽ʲ⁾αᵢαⱼ K(x⁽ⁱ⁾, x⁽ʲ⁾)
s.t.   0 ≤ αᵢ ≤ C,   Σᵢ αᵢy⁽ⁱ⁾ = 0
```

and predicting with (6.15), `f(x) = Σᵢ αᵢy⁽ⁱ⁾K(x⁽ⁱ⁾, x) + b`, where only
the support vectors (`αᵢ > 0`) contribute.

**The two-variable step (6.8, the heart of the file).** Pick a pair
`(i, j)`. The equality constraint fixes `αᵢy⁽ⁱ⁾ + αⱼy⁽ʲ⁾ = ζ` (6.22), so
`W` restricted to the pair is a quadratic in `αⱼ` alone. With the errors
`Eₖ = f(x⁽ᵏ⁾) − y⁽ᵏ⁾` and `η = Kᵢᵢ + Kⱼⱼ − 2Kᵢⱼ` (the curvature,
`‖φ(x⁽ⁱ⁾) − φ(x⁽ʲ⁾)‖² ≥ 0`), its maximiser is

```
αⱼ_unclipped = αⱼ + y⁽ʲ⁾(Eᵢ − Eⱼ)/η
αⱼ_new       = clip(αⱼ_unclipped, L, H)
αᵢ_new       = αᵢ + y⁽ⁱ⁾y⁽ʲ⁾(αⱼ − αⱼ_new)          (keeps 6.22)
```

with the segment of the line inside the box `[0, C]²`:
`L = max(0, αⱼ − αᵢ)`, `H = min(C, C + αⱼ − αᵢ)` if `y⁽ⁱ⁾ ≠ y⁽ʲ⁾`;
`L = max(0, αᵢ + αⱼ − C)`, `H = min(C, αᵢ + αⱼ)` if `y⁽ⁱ⁾ = y⁽ʲ⁾`.
After the step, values within `1e-12·C` of a bound are set to the bound
exactly, so round-off cannot leave an `α` at `C(1 − 1e-16)` and stall the
next step. The vector `u = K(α ⊙ y)` (so `f = u + b`) is updated with two
columns of `K`, `O(n)` per step.

**Choosing the pair.** The notes leave the heuristic to Platt. Two
rules, sharing the step above:

- **`selection="max_violating"` (default).** Keerthi et al.'s rule, the
  one LIBSVM (and so scikit-learn) uses in first-order form. Write
  `Fₖ = uₖ − y⁽ᵏ⁾` (the error without `b`). The KKT conditions 6.16–6.18
  hold for some `b` exactly when
  `max_{k ∈ I_low} Fₖ ≤ min_{k ∈ I_up} Fₖ`, where
  `I_up = {y = +1, α < C} ∪ {y = −1, α > 0}` (examples whose `αy` can go
  up) and `I_low = {y = +1, α > 0} ∪ {y = −1, α < C}` (can go down).
  Each step takes `i = arg min_{I_up} F` and `j = arg max_{I_low} F`, the
  pair that violates the conditions most, and stops when the gap
  `F_j − F_i ≤ 2·tol`. This converges to `tol` reliably and in few steps,
  which the scikit-learn comparison needs.
- **`selection="random"`.** The "simplified SMO" of the CS229 problem
  sets, which follows the notes' outline most literally: sweep `i` over
  the examples; if `αᵢ` violates its KKT condition by more than `tol`
  (`y⁽ⁱ⁾Eᵢ < −tol` with `αᵢ < C`, or `y⁽ⁱ⁾Eᵢ > tol` with `αᵢ > 0`), pick
  `j ≠ i` at random and take the step (skipping it if `L = H`, `η ≤ 0`
  or `αⱼ` moves less than `1e-5`). `b` is kept current with Platt's rule
  (`b₁`, `b₂`, below), because the KKT check needs `Eᵢ`. Stop after
  `max_passes` consecutive sweeps with no change. It is slower and stops
  short of a tight `tol`; it is here for the rebuild step of the gate.

Platt's `b` update (random rule only):
`b₁ = b − Eᵢ − y⁽ⁱ⁾Δαᵢ Kᵢᵢ − y⁽ʲ⁾Δαⱼ Kᵢⱼ`,
`b₂ = b − Eⱼ − y⁽ⁱ⁾Δαᵢ Kᵢⱼ − y⁽ʲ⁾Δαⱼ Kⱼⱼ`; `b = b₁` if `0 < αᵢ < C`, else
`b₂` if `0 < αⱼ < C`, else `(b₁ + b₂)/2`.

**The final `b`.** Equation 6.13 is for the hard margin only (the notes
point to Platt). For a free support vector (`0 < αₖ < C`), 6.18 says
`y⁽ᵏ⁾f(x⁽ᵏ⁾) = 1`, so `b = y⁽ᵏ⁾ − uₖ`. Both rules finish by setting `b` to
the mean of that over the free support vectors (exact at the optimum,
averaged for round-off), or, if there are none, to the midpoint of the
interval the KKT conditions allow, `−(max_{I_low} F + min_{I_up} F)/2`.
This is LIBSVM's rule, so `intercept_` compares with scikit-learn.

The Gram matrix is computed once, `n × n` (fine for the "small data" of
the plan; no kernel cache or shrinking).

Callers: the tests; the Module 4 experiment
(`experiments/svm_decision_boundary.py`).

Out of scope: Platt's full two-loop heuristic with an error cache,
second-order pair selection (LIBSVM's WSS2), shrinking, kernel caching,
multiclass, probability outputs, `nu`-SVM, regression (SVR).

## Structures

### Notation

| Code | Notes (ch. 6) | Meaning |
|---|---|---|
| `alphas_` | `α` (6.12, 6.19) | Dual variables, all `n` of them |
| `C` | `C` (6.7) | Box bound; same as scikit-learn's `C` |
| `y` (internal, `±1`) | `y⁽ⁱ⁾` | Labels as the notes write them |
| `K` (local) | `Kᵢⱼ = K(x⁽ⁱ⁾, x⁽ʲ⁾)` | Gram matrix |
| `u` (local) | `Σⱼ αⱼy⁽ʲ⁾K(x⁽ʲ⁾, x⁽ⁱ⁾)` | `f(x⁽ⁱ⁾) − b`, kept current |
| `E` | `Eᵢ = f(x⁽ⁱ⁾) − y⁽ⁱ⁾` (Platt) | Error |
| `F` | `Eᵢ − b` | Error without `b` (Keerthi) |
| `eta` | `η` (Platt; `−2a` in the notes' `aα₂² + bα₂ + c`) | Curvature along the pair |
| `L`, `H` | `L`, `H` (6.8) | Ends of the feasible segment |
| `intercept_` | `b` | |
| `dual_coef_` | `αᵢy⁽ⁱ⁾` for the support vectors | scikit-learn's layout, `(n_SV,)` |
| `support_` | `{i : αᵢ > 0}` | Indices of the support vectors |
| `coef_` (linear kernel) | `w = Σᵢ αᵢy⁽ⁱ⁾x⁽ⁱ⁾` (6.10) | |
| `dual_objective_` | `W(α)` | At the solution |
| `tol` | `tol` (6.8: "around 0.01 to 0.001") | KKT tolerance |

### Public interface

```python
class SVC(MarginClassifier):
    def __init__(self, C=1.0, kernel="rbf", gamma=None, degree=3, coef0=1.0,
                 tol=1e-3, selection="max_violating", max_iter=1_000_000,
                 max_passes=10, seed=0): ...
    def fit(self, X, y) -> "SVC": ...
    @property
    def coef_(self) -> np.ndarray: ...       # linear kernel only
    # inherited: decision_function, predict, score

def dual_objective(alphas, y, K) -> float
def take_step(i, j, alphas, y, K, u, C) -> bool
```

### Class and function reference

#### `SVC` (class)

A binary soft-margin support vector classifier with a kernel, trained by
SMO on the dual. Use it for non-linear classification on up to a few
thousand examples.

- `__init__(C=1.0, kernel="rbf", gamma=None, degree=3, coef0=1.0,
  tol=1e-3, selection="max_violating", max_iter=1_000_000,
  max_passes=10, seed=0)`: `C > 0`; the kernel arguments as in
  `KernelRidge` (only the ones a kernel takes are passed; `gamma = None`
  is `core.kernels`' `1/p`, which differs from scikit-learn's default
  `"scale"`, so tests pass `gamma` explicitly; `coef0` defaults to 1, the
  notes' `c`, where scikit-learn's `SVC` defaults to 0). `tol` is the KKT
  tolerance; `selection` is `"max_violating"` or `"random"`; `max_iter`
  caps the pair steps (`"max_violating"`) and `max_passes` is the
  random rule's stopping count; `seed` seeds the random rule. `ValueError`
  for a non-positive `C` or `tol`, or an unknown kernel or selection.
- `fit(X, y)`: checks `X`, encodes `y` to `±1` (base), builds `K`, runs
  SMO from `α = 0` (feasible: `Σ αy = 0`), computes the final `b`, and
  stores the fields below. If `max_iter` is reached first it warns
  (`RuntimeWarning`) and sets `converged_ = False`. Returns `self`.
- `coef_` (property): `w = Σᵢ αᵢy⁽ⁱ⁾x⁽ⁱ⁾` (6.10), `(p,)`, only for
  `kernel="linear"`; otherwise `AttributeError` (as in scikit-learn,
  where `w` lives in feature space).
- `decision_function(X)` (inherited): `K(X, support_vectors_) @
  dual_coef_ + intercept_`, (6.15).
- `predict`, `score` (inherited).

#### `dual_objective(alphas, y, K)`

`W(α) = Σᵢ αᵢ − ½ (α ⊙ y)ᵀK(α ⊙ y)` (6.19). Used by `fit` to record
`dual_objective_`, and by the tests (gradient check, monotone increase,
comparison with scikit-learn's `α`).

- **Arguments:** `alphas` `(n,)`, `y` `(n,)` in `{−1, 1}`, `K` `(n, n)`.
- **Returns:** float.

#### `take_step(i, j, alphas, y, K, u, C)`

The SMO two-variable step above, in place: updates `alphas[i]`,
`alphas[j]` and `u`. This is the 20-to-40-line core that the gate's
rebuild step rewrites; both selection rules call it.

- **Arguments:** indices `i ≠ j`; `alphas` `(n,)` and `u` `(n,)`
  (modified); `y`, `K`, `C` as above.
- **Returns:** `True` if the pair moved, `False` if `L = H`, or the
  clipped step is zero.
- With `η ≤ 0` (two identical inputs, or a kernel that is not PSD) it uses
  `η = 1e-12`: `W` is then linear along the segment and the clipped step
  goes to the better end, as Platt's paper prescribes by evaluating both
  ends.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_up_low(alphas, y, C)` | Boolean masks `I_up`, `I_low` |
| `_smo_max_violating(K, y, C, tol, max_iter)` | The default loop; returns `(alphas, u, n_iter, converged)` |
| `_smo_random(K, y, C, tol, max_passes, seed)` | The simplified loop with Platt's `b`; returns `(alphas, u, n_iter, converged)`, where `n_iter` counts sweeps |
| `_intercept(alphas, y, u, C)` | The final `b` (free support vectors, else the midpoint) |
| `SVC._decision(X)` | (6.15) through the stored support vectors |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `alphas_` | `(n,)` float | `α`, every entry in `[0, C]`, `Σ αᵢy⁽ⁱ⁾ = 0` to round-off |
| `support_` | `(n_SV,)` int | Indices with `αᵢ > 0` |
| `support_vectors_` | `(n_SV, p)` float | `X[support_]` |
| `dual_coef_` | `(n_SV,)` float | `αᵢy⁽ⁱ⁾` for `i` in `support_` (scikit-learn stores `(1, n_SV)`) |
| `intercept_` | float | `b` |
| `dual_objective_` | float | `W(α)` |
| `n_iter_` | int | Pair steps (`"max_violating"`) or sweeps (`"random"`) |
| `converged_` | bool | |
| `classes_`, `n_features_in_` | | From the base |

### Contracts

- `0 ≤ αᵢ ≤ C` exactly (bounds are snapped), `|Σ αᵢy⁽ⁱ⁾| ≤ 1e-10·C·n`.
- At convergence with `"max_violating"`, the KKT conditions 6.16–6.18
  hold to `tol` in the sense `max_{I_low} F − min_{I_up} F ≤ 2·tol`: no
  margin is off by more than `2·tol` given the best `b`.
- `W(α)` never decreases from one step to the next (each step maximises
  `W` along a feasible segment that contains the current point).
- `X` is copied; the Gram matrix is not stored after `fit`.

### Dependencies

NumPy; `mlfs.svm.base` (`MarginClassifier`, `kernel_function`);
`mlfs.core.validation` (`check_X`). It does not import
`pegasos.py`, `kernel_ridge.py` or any other model package.

## Tests

`tests/test_smo.py`, on two fixtures added to `tests/conftest.py`:
`svm_linear_data` (`n = 400`, 5 standardised features, 10% label noise)
and `svm_ring_data` (`n = 200`, 2 features, a noisy circle inside a ring,
not linearly separable).

1. **Gradient check.** `take_step` maximises `W` along its segment:
   with an unclipped step, the numerical derivative of
   `W(α + s·d)` in `s` at the new point is below `1e-7` (relative to
   `|y(Eᵢ − Eⱼ)|` at the start), where `d` is the pair direction
   (`dⱼ = 1`, `dᵢ = −y⁽ⁱ⁾y⁽ʲ⁾`). Also: the numerical gradient of
   `dual_objective` equals `1 − y ⊙ (K(α ⊙ y))`, the formula the code
   relies on through `u` (`1e-7` relative).
2. **Agreement with scikit-learn.** `SVC` with `tol=1e-8` against
   `sklearn.svm.SVC(tol=1e-8)` with the same kernel parameters, for the
   RBF kernel on `svm_ring_data` (`C ∈ {0.5, 10}`), the polynomial kernel
   (degree 3, `coef0 = 1`) and the linear kernel on `svm_linear_data`:
   - the support-vector set `support_` is identical;
   - `alphas_` to `1e-5` and `intercept_` to `1e-5` (RBF and polynomial;
     the RBF dual is strictly concave, so `α` is unique);
   - for the linear kernel, where `α` need not be unique, `coef_` and
     `intercept_` to `1e-5`;
   - `decision_function` to `1e-5` and `predict` identical on held-out
     points.
3. **Invariants.**
   - **KKT conditions (6.16–6.18)** at the solution, recomputed in the
     test from `alphas_` and `decision_function` on the training data:
     `αᵢ = 0 ⇒ y⁽ⁱ⁾f ≥ 1 − 2·tol`; `αᵢ = C ⇒ y⁽ⁱ⁾f ≤ 1 + 2·tol`;
     `0 < αᵢ < C ⇒ |y⁽ⁱ⁾f − 1| ≤ 2·tol`.
   - **Feasibility.** `0 ≤ α ≤ C` and `Σ αᵢy⁽ⁱ⁾ = 0` to `1e-10`.
   - **`W` never decreases** over the steps (recorded by running
     `take_step` by hand along `_smo_max_violating`'s choices).
   - **Strong duality.** For the linear kernel, the primal
     `½‖w‖² + C Σ ξᵢ` (from `hinge_objective`, scaled by `nC`) at
     `(coef_, intercept_)` equals `dual_objective_` to `1e-6` relative.
   - **Hard-margin limit.** On linearly separable data with `C = 1e6`,
     every training point has `y⁽ⁱ⁾f ≥ 1 − 1e-6` and `intercept_` matches
     equation 6.13 to `1e-6`.
   - **The random rule** reaches `dual_objective_` within `1e-3`
     relative of the max-violating rule and agrees on at least 98% of
     training predictions.
   - **Only support vectors matter.** Refitting on `X[support_]` alone
     gives the same `decision_function` to `1e-6`.
4. **Behaviour.** Three classes raise; `C ≤ 0`, unknown kernel or
   selection raise; `coef_` on an RBF model raises `AttributeError`;
   `max_iter=5` warns and sets `converged_ = False`; string labels
   round-trip; inputs are not modified.

The plan's Gram check (5.4, every Gram matrix symmetric PSD) is
`tests/test_svm_gram.py`: for the linear, polynomial and RBF kernels on
random data, `K = Kᵀ` exactly and the smallest eigenvalue is at least
`−1e-10·‖K‖`; and a non-kernel (`k(x, z) = −‖x − z‖²`) gives a negative
eigenvalue, so the check can fail.

## Code walkthrough

### `dual_objective` and `u`

`W(α) = Σα − ½ vᵀKv` with `v = α ⊙ y`. Its gradient is
`∂W/∂αₖ = 1 − y⁽ᵏ⁾(K(α ⊙ y))ₖ = 1 − y⁽ᵏ⁾uₖ`, which is why the loops keep
`u = K(α ⊙ y)` current rather than `α ⊙ y`: every quantity SMO needs
(`Eₖ`, `Fₖ`, the KKT check, the final `b`) is a function of `u`, and a
step changes `u` by two scaled columns of `K`, `O(n)`.

### `take_step(i, j, alphas, y, K, u, C)`

```python
s = y[i]·y[j]
L, H = segment of αᵢy⁽ⁱ⁾ + αⱼy⁽ʲ⁾ = ζ inside [0, C]²     # two cases on s
if L >= H: return False
η = max(Kᵢᵢ + Kⱼⱼ − 2Kᵢⱼ, 1e-12)
αⱼ' = clip(αⱼ + y⁽ʲ⁾((uᵢ − y⁽ⁱ⁾) − (uⱼ − y⁽ʲ⁾))/η, L, H)
αᵢ' = αᵢ + s(αⱼ − αⱼ')
snap αᵢ', αⱼ' to 0 or C if within 1e-12·C
if nothing moved: return False
u += (αᵢ' − αᵢ)y⁽ⁱ⁾K[:, i] + (αⱼ' − αⱼ)y⁽ʲ⁾K[:, j]
```

- `Eᵢ − Eⱼ = (uᵢ − y⁽ⁱ⁾) − (uⱼ − y⁽ʲ⁾)`: `b` cancels, so the step needs
  no threshold at all. Only the random rule's KKT test needs `b`.
- **Why the snap.** The prototype stalled on the linear kernel: after a
  clipped step `αᵢ' = αᵢ + s(αⱼ − αⱼ')` came out as `0.9999999999999999`
  for `C = 1`, so the example stayed in `I_up` ("can still go up"), was
  chosen again, and its feasible segment had length `1e-16`. The loop
  then spent `max_iter` steps doing nothing. Setting values within
  `1e-12·C` of a bound to the bound removes that. (LIBSVM does the same
  by assigning the bound exactly when it clips.)
- `η` floored at `1e-12`: for identical inputs `η = 0` and `W` is linear
  along the segment, so a huge unclipped step clipped to `L` or `H` is
  the right answer.

### `_smo_max_violating`

```python
for it in range(max_iter):
    F = u − y
    up, low = _up_low(alphas, y, C)
    i = argmin F over I_up;  j = argmax F over I_low
    if F[j] − F[i] ≤ 2·tol: converged
    take_step(i, j, ...)
```

`F` and the masks are recomputed each step in `O(n)` vectorised work;
there is no error cache to maintain. For the chosen pair
`Fᵢ < Fⱼ`, the step direction is `Δαⱼ ∝ −y⁽ʲ⁾`, `Δαᵢ ∝ y⁽ⁱ⁾`, exactly the
directions membership of `I_low` and `I_up` allows, so the step is
strictly positive unless the segment is degenerate; a failed step returns
`converged = False` rather than looping.

### `_smo_random`

The simplified SMO of the CS229 handout: sweep `i`; test the KKT
condition with the current `b`; random `j ≠ i`
(`j = integers(n − 1)`, then `j += j ≥ i`); skip if `η ≤ 0`; take the
step; update `b` with Platt's `b₁`/`b₂` rule; count the step as a change
only if `αⱼ` moved by at least `1e-5`. It stops after `max_passes`
sweeps in a row without a change, or after `max_iter` sweeps.

### `_intercept` and `fit`

`_intercept` averages `y⁽ᵏ⁾ − uₖ` over free support vectors (6.18 says
each equals `b`), falling back to the midpoint `−(max_{I_low}F +
min_{I_up}F)/2`. `fit` stores `support_ = flatnonzero(α > 0)` (exact,
thanks to the snap), `dual_coef_ = αy` on those, and the rest of the
fields; `coef_` is the property `dual_coef_ @ support_vectors_` (6.10).
`_decision` evaluates the kernel against the support vectors only
(6.15).

### What the tests show

- Against `sklearn.svm.SVC` with `tol = 1e-8`: the same support-vector
  sets for RBF (`C = 0.5` and `10`), polynomial and linear kernels;
  `alphas_` within about `1e-7` (`C = 0.5`) to `1e-5` (`C = 10`); `w`
  within `4e-7` for the linear kernel; `intercept_` within `1e-7`. A few
  hundred pair steps on 200 to 400 examples.
- KKT conditions 6.16–6.18 hold to `2·tol` on the training data; the
  primal (from `hinge_objective`) equals `W(α)` to `1e-6` for the linear
  kernel (strong duality); with `C = 1e6` on separable data `b` is
  equation 6.13.
- Refitting on the support vectors alone gives the same decision
  function.
- The random rule ends within `2e-4` of the optimal `W` and agrees on
  99.5 to 100% of training predictions, in a few hundred sweeps.

### Changes from the design

- The random rule also stops after `max_iter` sweeps (the design gave it
  only `max_passes`), so it cannot run forever when `tol` is too tight
  to reach; `n_iter_` counts sweeps for it.
- The `take_step` gradient check starts from a perturbed optimum and
  steps between free support vectors: from `α = 0` (as first written)
  almost every step was clipped, so the "derivative is zero after an
  unclipped step" check ran on almost no steps. The test now requires at
  least 15 unclipped steps out of 20.
