# `mlfs/svm/pegasos.py` (optional)

Status: Walkthrough done
Module: 4, kernels and SVM
Derivation: `notes/svm.md` (notes 6.7 gives the soft-margin primal; the
Pegasos algorithm itself is not in the notes: Shalev-Shwartz, Singer,
Srebro and Cotter, "Pegasos: Primal Estimated sub-GrAdient SOlver for
SVM", Mathematical Programming 2011)

## Purpose

A linear SVM fitted in the **primal** by stochastic subgradient descent,
as the contrast to SMO's dual. It shows that the soft-margin SVM of 6.7 is
an ordinary regularised loss minimisation, hinge loss plus `‖w‖²`, which
can be attacked like logistic regression in Module 2, only with a
non-differentiable loss.

The objective is the 6.7 primal divided by `nC` (`svm.base.hinge_objective`):

```
J(w, b) = (λ/2)‖w‖² + (1/n) Σᵢ max(0, 1 − y⁽ⁱ⁾(wᵀx⁽ⁱ⁾ + b)),     λ = 1/(nC)
```

**Algorithm (Pegasos, mini-batch version).** Start at `w = 0`, `b = 0`.
For `t = 1, 2, …, T`:

1. Draw a minibatch `A_t` of `k` indices uniformly with replacement.
2. Step size `η_t = 1/(λt)`.
3. Subgradient on the batch, from `hinge_objective(X[A_t], y[A_t], w, b, λ)`:
   `g_w = λw − (1/k) Σ_{i∈A_t, margin<1} y⁽ⁱ⁾x⁽ⁱ⁾`, `g_b = −(1/k) Σ y⁽ⁱ⁾`.
4. `w := w − η_t g_w`, `b := b − η_t g_b`. (The `w` step is the paper's
   `w := (1 − η_tλ)w + (η_t/k) Σ y⁽ⁱ⁾x⁽ⁱ⁾`.)
5. Optional projection (on by default): `w := min(1, (1/√λ)/‖w‖)·w`.
   The optimum satisfies `‖w*‖ ≤ 1/√λ` (from strong duality, as in the
   paper; the argument is unchanged by the unpenalised `b`), so this
   never cuts off the solution and it keeps early iterates, where `η_t`
   is large, from overshooting.

The step `1/(λt)` is what the strong convexity of `(λ/2)‖w‖²` allows:
the paper shows `Õ(1/(λε))` iterations for accuracy `ε`, independent of
`n`. The returned model is the last iterate (`average=False`) or the
average of the iterates over the second half of the run
(`average=True`), which is smoother.

**The intercept.** The paper drops `b`, or appends a constant feature and
so penalises it. Here `b` is unpenalised, as in 6.7 and in scikit-learn's
`SVC`, so the two compare on the same objective; it gets the same step
`η_t`. That loses the paper's convergence guarantee for `b` (the
objective is no longer strongly convex in `b`), which the tests check
empirically instead: on standardised data it converges.

Callers: the tests; the user, as the "primal" side of the module.

Out of scope: kernels in the primal (the paper's kernelised Pegasos),
sparse data, learning-rate schedules other than `1/(λt)`, multiclass.

## Structures

### Notation

| Code | Notes / paper | Meaning |
|---|---|---|
| `coef_`, `intercept_` | `w`, `b` (6.2) | |
| `alpha` | `λ` (paper) `= 1/(nC)` (6.7's `C`) | Penalty on the averaged objective |
| `batch_size` | `k` (paper) | Minibatch size |
| `t` | `t` | Step counter, from 1 |
| `1 / (alpha * t)` | `η_t` | Step size |
| `objective_history_` | `J(w, b)` | Full-data objective after each epoch |

### Public interface

```python
class PegasosSVM(MarginClassifier):
    def __init__(self, alpha=1e-2, n_epochs=50, batch_size=1, project=True,
                 average=False, seed=0): ...
    def fit(self, X, y) -> "PegasosSVM": ...
    def objective(self, X, y) -> float: ...
    # inherited: decision_function, predict, score
```

### Class and function reference

#### `PegasosSVM` (class)

A linear soft-margin SVM trained by Pegasos. Use it for a linear SVM on
data too large for the dual (its cost per step does not grow with `n`).

- `__init__(alpha=1e-2, n_epochs=50, batch_size=1, project=True,
  average=False, seed=0)`: `alpha` is `λ > 0` (`ValueError` otherwise;
  `λ = 0` would make the first step infinite). The run is
  `T = n_epochs · ⌈n / batch_size⌉` steps, so `n_epochs` passes over the
  data on average. `project` switches step 5; `average` returns the
  averaged iterate; `seed` seeds the minibatch draws. `ValueError` for a
  non-positive `n_epochs` or `batch_size`.
- `fit(X, y)`: checks `X` and encodes `y` to `±1` (base), runs the loop
  above, stores `coef_`, `intercept_`, `n_iter_` (`T`),
  `objective_history_` (`J` at `w = 0, b = 0`, which is 1, then after each
  epoch) and `n_features_in_`. Returns `self`.
- `objective(X, y)`: `J(coef_, intercept_)` on `(X, y)` with labels
  encoded as in `fit`, the number the tests compare across solvers.
- `decision_function(X)` (inherited): `X @ coef_ + intercept_`.
- `predict`, `score` (inherited).

#### Internal helpers

| Helper | What it does |
|---|---|
| `PegasosSVM._decision(X)` | `X @ coef_ + intercept_` |
| `PegasosSVM._run(X, y)` | The loop: draws all `T × k` indices up front from `default_rng(seed)`, steps, projects, averages; returns `(w, b, history)` |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `coef_` | `(p,)` float | `w` |
| `intercept_` | float | `b` |
| `n_iter_` | int | `T`, the number of steps |
| `objective_history_` | `(n_epochs + 1,)` float | Full-data `J` at the start and after each epoch (of the current iterate, or the running average when `average=True` and past the half-way point) |
| `classes_`, `n_features_in_` | | From the base |

### Contracts

- `alpha` is the paper's `λ`; to match `SVC(C)` on `n` examples use
  `alpha = 1/(nC)`.
- Deterministic given `seed`.
- `J` is not monotone along the run (stochastic steps); only its trend
  is tested.

### Dependencies

NumPy; `mlfs.svm.base` (`MarginClassifier`, `hinge_objective`);
`mlfs.core.validation` (`check_X`). It does not import `smo.py` or any
other model package.

## Tests

`tests/test_pegasos.py`, on a linearly non-separable 5-feature binary set
(`n = 400`, standardised) from a new `svm_linear_data` fixture.

1. **Gradient check.** The subgradient Pegasos steps along is
   `hinge_objective`'s, checked in `tests/test_svm_base.py`; here, one
   Pegasos step from a fixed `(w, b)` with `project=False` equals
   `(w, b) − η_t·(g_w, g_b)` computed from that function on the same
   batch, to `1e-12`.
2. **Agreement with scikit-learn.** With `alpha = 1/(nC)` for `C = 0.25`,
   after 100 epochs: `objective` is within 1% of the objective at
   `SVC(kernel="linear", C=C, tol=1e-8)`'s `coef_`, `intercept_`;
   `coef_` is within `0.05` of scikit-learn's (max abs, on standardised
   data); training predictions agree on at least 98% of points.
3. **Invariants.**
   - **Projection.** With `project=True`, `‖coef_‖ ≤ 1/√λ` after every
     run, and scikit-learn's `‖w*‖` also satisfies it (the bound holds at
     the optimum).
   - **Convergence trend.** The objective gap to scikit-learn's optimum
     after 100 epochs is below the gap after 5 epochs, for both
     `average=False` and `average=True`.
   - **The first step from 0.** With `batch_size = n` and `t = 1`,
     `η₁ = 1/λ` and `w = 0`: the first step lands on
     `(1/(λn)) Σᵢ y⁽ⁱ⁾x⁽ⁱ⁾` (before projection), a closed form.
4. **Behaviour.** Non-positive `alpha`, `n_epochs` or `batch_size`
   raise; same `seed` gives the same `coef_`; string labels round-trip;
   three classes raise; inputs are not modified.

## Code walkthrough

### `PegasosSVM._run`

```python
batches = default_rng(seed).integers(n, size=(T, k))      # all draws up front
w, b = 0, 0
for t in 1..T:
    _, g_w, g_b = hinge_objective(X[A_t], y[A_t], w, b, λ)
    η = 1 / (λ t)
    w, b = w − η g_w, b − η g_b
    if project and ‖w‖ > 1/√λ: w *= (1/√λ) / ‖w‖
    if average and t > T/2: accumulate w, b
    if t is the end of an epoch: record J on the full data
```

- **One subgradient function.** The step uses `svm.base.hinge_objective`
  on the minibatch, the same function the tests gradient-check and use to
  compare with scikit-learn, so the update and the objective cannot
  drift apart. `w − η(λw − (1/k)Σ yx)` is the paper's
  `(1 − ηλ)w + (η/k)Σ yx`.
- **`t = 1`.** `η₁ = 1/λ`, so the first step from `w = 0` is
  `(1/(λk)) Σ yᵢxᵢ` over the batch: the decay term `(1 − η₁λ)w` is zero
  whatever `w` was. That is why Pegasos needs no initial step size.
- **Projection** rescales `w` onto the ball of radius `1/√λ`; `b` is not
  projected.
- **Averaging** keeps running sums over the second half of the run
  (`t > T // 2`); the history then reports the running average once it
  exists.
- All minibatch indices are drawn in one call, so a run is reproducible
  from `seed` and the loop body has no RNG calls.

### `fit` and `objective`

`fit` checks `X`, encodes `y` to `±1` through the base, runs `_run` and
stores the results. `objective(X, y)` maps `y` with `lookup_labels`
(an unseen label raises) to `±1` and returns `hinge_objective`'s value.

### What the tests show

On `svm_linear_data` (`n = 400`, `C = 0.25`, so `λ = 0.01`):

| Epochs | Average | Objective gap to scikit-learn | max ‖w − w*‖ |
|---|---|---|---|
| 5 | no | 1.0% | 0.17 |
| 5 | yes | 4.8% | 0.11 |
| 100 | no | 0.31% | 0.03 |
| 100 | yes | 0.15% | 0.03 |

Training predictions agree with `SVC(kernel="linear")` on 99.5% (last
iterate) to 100% (average) of points after 100 epochs. Averaging is
worse after 5 epochs because the average still contains the early,
large-step iterates; it overtakes by 100. The unpenalised `b` converged
without trouble on standardised data.

### Changes from the design

- The one-step test runs from `w = 0` with `n_epochs = 1` and
  `batch_size = n` (a single step), rather than from an arbitrary
  `(w, b)`: `fit` always starts at zero, and from zero the step also has
  the closed form checked in the same test.
