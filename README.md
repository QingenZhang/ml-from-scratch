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

## Reading

The derivations follow the CS229 lecture notes by Tengyu Ma and Andrew Ng:
[main_notes.pdf](https://cs229.stanford.edu/main_notes.pdf) (the version dated
23 August 2026; section numbers in this repo refer to it).

## Layout

| Path | Contents |
|---|---|
| `mlfs/core/` | shared utilities: `gradcheck`, `optim`, `numerics`, `metrics`, `splits`, `kernels`, `validation` |
| `mlfs/<module>/` | one package per module (table below) |
| `tests/` | one test file per implementation file ([naming rule](design/README.md#test-file-names)) |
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
- **`mlfs.core.numerics`**: stable `logsumexp`, `sigmoid`, `log_sigmoid`,
  `softmax` and `log_softmax`, and Cholesky solves (`cholesky`,
  `solve_triangular`, `cho_solve`, `cholesky_solve`) so no module forms an
  explicit inverse.
- **`mlfs.core.metrics`**: `accuracy_score`, `log_loss`, `mean_squared_error` and
  `r2_score`, each `metric(y_true, y_pred) -> float`.
- **`mlfs.core.splits`**: `train_test_split`, `KFold` (same folds as scikit-learn
  without shuffling) and `cross_val_score(model, X, y, metric)`.
- **`mlfs.core.kernels`**: `linear_kernel`, `polynomial_kernel`, `rbf_kernel` and
  `squared_distances`, with scikit-learn's parameterisation, plus
  `make_kernel("rbf", gamma=...)` for models that take a kernel by name.
- **`mlfs.core.validation`**: `check_X` and `check_Xy` (2-d, non-empty, finite
  float copies), `add_intercept` (the notes' `x_0 = 1` column) and
  `encode_labels` (class labels to indices `0..K-1`) with its prediction-time
  partner `lookup_labels`, shared by every model
  so no model package imports another.

Each file's design and code walkthrough is in [`design/core/`](design/core/).

## Modules

The full plan, schedule and per-module checklist live in
[`BUILD_PLAN.md`](BUILD_PLAN.md), which is the tracker for Phase 1.

| # | Module | Status | Figure | What broke |
|---|---|---|---|---|
| 0 | Shared utilities (`core`) | done | | |
| 1 | Linear regression (`linear`) | code and figure done; gate pending | [double descent](experiments/linear_double_descent.png) | |
| 2 | GLMs (`glm`) | code and figure done; gate pending | [GD vs Newton](experiments/glm_newton_vs_gd.png) | |
| 3 | Generative classifiers (`generative`) | code and figure done; gate pending | [GDA vs logistic](experiments/generative_learning_curve.png) | |
| 4 | Kernels and SVM (`svm`) | code and figure done; gate pending | [SVM boundary over γ and C](experiments/svm_decision_boundary.png) | |
| 5 | Neural network (`nn`) | code and figure done; gate pending | [MLP on MNIST](experiments/nn_mnist.png) | |
| 6 | Decision trees (`tree`) | not started | | |
| 7 | Ensembles (`ensemble`) | not started | | |
| 8 | Clustering and EM (`mixture`) | code and figures done; gate pending | [k-means local optima](experiments/mixture_kmeans.png), [EM vs k-means](experiments/mixture_em.png) | |
| 9 | PCA and ICA (`decomp`) | code and figure done; gate pending | [PCA vs ICA, cocktail party](experiments/decomp_pca_ica.png) | |

### Module 0: what broke

Gradient descent with line search hung at the end of the run instead of stopping.
Near the minimum, the true decrease (about `||g||^2 * step`) falls below float64
round-off on a loss of size O(1), so the trial loss rounds to exactly the
current loss and Armijo's `<=` test accepted it. The optimiser then took
thousands of 1e-9 steps until `max_iter`. The fix was to require a strict
decrease too, and to accept that `||g||` much below `sqrt(eps * |f|)` cannot
be reached by a line search.
