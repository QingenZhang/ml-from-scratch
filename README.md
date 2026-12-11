# ml-from-scratch

Classical machine learning algorithms derived on paper, implemented in NumPy and
checked against scikit-learn. Phase 1 of the study plan, January to March 2027.

**Ground rules.** The implementation uses NumPy only. scikit-learn appears in
`tests/` as the reference answer and nowhere else (CI enforces this).
Every algorithm goes through five steps: derive, implement, verify, experiment,
and record what broke.

```bash
pip install -e ".[test]"
pytest
```

## Layout

| Path | Contents |
|---|---|
| `mlfs/core/` | shared utilities: `gradcheck`, `optim`, `metrics`, `splits`, `kernels` |
| `mlfs/<module>/` | one package per module (table below) |
| `tests/` | one test file per implementation file |
| `notes/` | one derivation per module |
| `design/` | one design doc per implementation file, written before the code, with a code walkthrough added after ([convention](design/README.md)) |
| `experiments/` | one script and one figure per module |

## Shared utilities

- **`mlfs.core.gradcheck`**: `check_grad(f, grad, x)` compares an analytic gradient
  with a central-difference one and reports the relative error
  `||g_num - g_ana|| / (||g_num|| + ||g_ana||)`. The result is truthy when the error
  is at most `tol` (default 1e-7), so `assert check_grad(...)` works in tests.
  `check_grads` does the same for a dict of named parameter arrays (for the MLP).
- **`mlfs.core.optim`**: `GradientDescent`, `SGD` (momentum, optional Nesterov) and
  `Newton` (damped, Cholesky solve) share one interface:
  `opt.minimize(Objective(loss, grad, hess, n_samples), w0) -> OptimResult`, where
  `OptimResult.loss_history` holds the full-data loss at `w0` and after each
  iteration (or each epoch for SGD).

## Modules

The full plan, schedule and per-module checklist live in
[`BUILD_PLAN.md`](BUILD_PLAN.md), which is the tracker for Phase 1.

| # | Module | Status | Figure | What broke |
|---|---|---|---|---|
| 0 | Shared utilities (`core`) | gradcheck, optim done; metrics, splits, kernels to do | | |
| 1 | Linear regression (`linear`) | not started | | |
| 2 | GLMs (`glm`) | not started | | |
| 3 | Generative classifiers (`generative`) | not started | | |
| 4 | Kernels and SVM (`svm`) | not started | | |
| 5 | Decision trees (`tree`) | not started | | |
| 6 | Ensembles (`ensemble`) | not started | | |
| 7 | Clustering and EM (`mixture`) | not started | | |
| 8 | PCA (`decomp`) | not started | | |
| 9 | Neural network (`nn`) | not started | | |

### Module 0: what broke

Gradient descent with line search hung at the end of the run instead of stopping.
Near the minimum, the true decrease (about `||g||^2 * step`) falls below float64
round-off on a loss of size O(1), so the trial loss rounds to exactly the
current loss and Armijo's `<=` test accepted it. The optimiser then took
thousands of 1e-9 steps until `max_iter`. The fix was to require a strict
decrease too, and to accept that `||g||` much below `sqrt(eps * |f|)` cannot
be reached by a line search.
