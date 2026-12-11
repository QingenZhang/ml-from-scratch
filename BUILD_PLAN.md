# Phase 1 build plan

Nine modules in twelve weeks, January to March 2027: each classical algorithm
derived on paper, implemented in NumPy, and verified against a reference
implementation.

This file is the tracker for Phase 1. Tick a box when its step is done, and
update the status table in the same commit as the work. It was migrated from
the "Phase 1 repo plan" tab of the ML Master's study plan; from now on this
file is the version to keep up to date.

## Status

Last updated: 11 Dec 2026.

| # | Module | Weeks | Status |
|---|---|---|---|
| 0 | Shared utilities (`core`) | 1 | Done: `gradcheck`, `optim`, `numerics`, `metrics`, `splits`, `kernels` |
| 1 | Linear regression (`linear`) | 1 | Not started |
| 2 | GLMs (`glm`) | 2 | Not started |
| 3 | Generative classifiers (`generative`) | 3 | Not started |
| 4 | Kernels and SVM (`svm`) | 4-5 | Not started |
| 5 | Decision trees (`tree`) | 6 | Not started |
| 6 | Ensembles (`ensemble`) | 7-8 | Not started |
| 7 | Clustering and EM (`mixture`) | 9 | Not started |
| 8 | PCA (`decomp`) | 10 | Not started |
| 9 | Neural network (`nn`) | 11 | Not started |
| - | Buffer and exit test | 12 | Not started |

## Ground rules

"From scratch" means NumPy only in the implementation, with no autograd and no
PyTorch. scikit-learn appears in tests as the reference answer and nowhere else.
AI-written implementation code is fine. The rule is understanding: no module is
done until its understanding gate passes.

Every algorithm goes through the same six steps, in this order.

1. **Derive.** Write the objective, the gradient or update rule, and the
   convergence argument by hand before any code is generated. This becomes a
   one-page note in `notes/`, and it is never AI-written.
2. **Specify the tests.** Decide the three checks yourself before seeing an
   implementation: a numerical gradient check, agreement with scikit-learn to a
   stated tolerance, and an invariant specific to the algorithm (listed in the
   table below).
3. **Implement.** A class with `fit` and `predict`, vectorised, with no loops
   over samples unless the algorithm is inherently sequential. Generate it,
   write it, or mix the two.
   Before any code, write its design doc in [`design/`](design/README.md)
   (purpose and structures: classes, data structures, interfaces). After the
   code works, add a code walkthrough section to the same doc.
4. **Pass the understanding gate.** Three checks, all required:
    - **Trace.** Annotate the core routine line by line against the equations
      in your note. Any line you cannot map to an equation gets resolved before
      moving on.
    - **Rebuild.** With the file closed, rewrite the core update from memory
      (the 20 to 40 lines that are the algorithm, not the plumbing) and get the
      existing tests to pass.
    - **Predict.** Before running, write down what one deliberate change will
      do, such as flipping a sign, dropping the regulariser or removing the
      log-sum-exp, then run it and compare.
5. **Experiment.** One figure on real data that shows a property of the
   method, such as a regularisation path or a decision boundary.
6. **Record what surprised you.** Three to five lines in the module README on
   where your prediction or your rebuild went wrong. This is the part worth
   rereading later.

A module is done when its tests pass in CI, its gate is passed, and its note
and figure are committed. Budget about 8 hours per module, most of it on the
derivation and the gate.

## Algorithms

The order follows dependency: each module reuses the optimisers or ideas of the
ones above it.

| # | Module | What to implement | How | Verification |
|---|---|---|---|---|
| 1 | Linear regression | OLS, ridge, lasso | OLS three ways: normal equations, QR, SVD, and compare conditioning. Ridge in closed form. Lasso by coordinate descent with soft-thresholding | Coefficients match scikit-learn to 1e-6. Lasso path: coefficients hit exactly zero as the penalty grows |
| 2 | GLMs | Logistic, softmax and Poisson regression | One exponential-family base class with a link function. Fit by gradient descent first, then Newton's method (IRLS), and compare iteration counts | Gradient check. Newton converges in under 10 iterations on well-conditioned data. Log-likelihood never decreases |
| 3 | Generative classifiers | Gaussian discriminant analysis (LDA, QDA), naive Bayes | Closed-form maximum likelihood. Work in log space throughout. Laplace smoothing for naive Bayes | LDA's decision boundary is linear and matches scikit-learn. Learning-curve plot against logistic regression on small samples |
| 4 | Kernels and SVM | Kernel ridge regression, linear SVM, kernel SVM | Kernel ridge in closed form first. Linear SVM in the primal by subgradient descent (Pegasos). Kernel SVM in the dual by simplified SMO, with RBF and polynomial kernels | KKT conditions hold at the solution to tolerance. Support-vector set and accuracy agree with scikit-learn's SVC on small data |
| 5 | Decision trees | CART for classification and regression | Recursive greedy splitting on Gini, entropy and variance. Sort each feature once per node and scan thresholds. Depth and minimum-leaf stopping, then cost-complexity pruning | Identical splits to scikit-learn on small datasets without ties. Training error reaches zero when grown without limits |
| 6 | Ensembles | Random forest, AdaBoost, gradient boosting | Forest: bootstrap plus per-split feature subsampling, with out-of-bag error. AdaBoost on stumps with the exponential-loss weights. Gradient boosting: fit trees to negative gradients for squared and logistic loss, with shrinkage | Out-of-bag error tracks held-out error. AdaBoost training error falls geometrically. Boosting's training loss is monotone at small learning rates |
| 7 | Clustering and EM | k-means, Gaussian mixture model | k-means with k-means++ seeding. GMM by EM with full covariances, log-sum-exp responsibilities and a covariance floor | k-means inertia and the EM log-likelihood never decrease. Log-likelihood matches scikit-learn from the same initialisation |
| 8 | PCA | PCA, probabilistic PCA, kernel PCA | PCA by eigendecomposition of the covariance and by SVD of the centred data; confirm they agree. Probabilistic PCA by EM. Kernel PCA with the centred Gram matrix | Components orthonormal. Explained variance matches scikit-learn. Components match up to sign |
| 9 | Neural network | Two-layer MLP with manual backprop | Forward and backward passes as explicit matrix expressions, softmax cross-entropy, minibatch SGD with momentum | Gradient check on every parameter to 1e-7 relative error. Above 97% test accuracy on MNIST |

Module 9 is the bridge to Phase 2 and covers the backprop derivation in the
Phase 1 exit test.

Datasets: synthetic data for every correctness test, then California housing
for regression, MNIST or Fashion-MNIST for classification, and one tabular set
such as UCI Adult for the trees and ensembles.

## Schedule

Twelve weeks from Monday 4 January to Sunday 28 March 2027. The two hardest
modules, SVM and ensembles, get two weeks each, and the last week is buffer.

| Week | Starts | Module | Note |
|---|---|---|---|
| 1 | 4 Jan | Shared utilities, then linear regression | Build the gradient checker and optimisers first; everything later depends on them |
| 2 | 11 Jan | GLMs | |
| 3 | 18 Jan | Generative classifiers | Light week; use the slack to catch up |
| 4-5 | 25 Jan | Kernels and SVM | Week 4: kernel ridge and Pegasos. Week 5: SMO |
| 6 | 8 Feb | Decision trees | |
| 7-8 | 15 Feb | Ensembles | Week 7: forest and AdaBoost. Week 8: gradient boosting |
| 9 | 1 Mar | Clustering and EM | |
| 10 | 8 Mar | PCA | |
| 11 | 15 Mar | Neural network | |
| 12 | 22 Mar | Buffer and exit test | Close open tests, tidy the README, then sit the closed-book derivations |

The problem sets run in parallel and should lead the code by a few days: do the
derivation questions on a topic before implementing it. If a module overruns by
more than a week, cut its optional parts (pruning, Poisson regression, kernel
PCA) before cutting a later module.

## Checklist

### Module 0: shared utilities (week 1)

- [x] `gradcheck`: central-difference gradient against the analytic one,
  reporting relative error. Used by modules 2, 4, 6 and 9.
  Design: [`design/core/gradcheck.md`](design/core/gradcheck.md).
- [x] `optim`: gradient descent, SGD with momentum, and Newton's method behind
  one interface, each returning the loss history.
  Design: [`design/core/optim.md`](design/core/optim.md).
- [x] `splits` and `metrics`: train/test split, k-fold cross-validation,
  accuracy, log-loss, MSE and R-squared.
  Design: [`design/core/splits.md`](design/core/splits.md),
  [`design/core/metrics.md`](design/core/metrics.md).
- [x] Numerical helpers (`numerics`): log-sum-exp, a stable sigmoid (plus
  log-sigmoid, softmax and log-softmax), and a Cholesky solve in place of
  explicit matrix inverses. `optim.Newton` now uses the shared solve.
  Design: [`design/core/numerics.md`](design/core/numerics.md).
- [x] `kernels`: linear, polynomial and RBF kernels for module 4.
  Design: [`design/core/kernels.md`](design/core/kernels.md).
- [x] Tooling: pytest, a fixed random seed in every test, and GitHub Actions
  running the suite on each push.

### Module 1: linear regression (week 1)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `ols.py` (normal equations, QR, SVD), `ridge.py`, `lasso.py`
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 2: GLMs (week 2)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `base.py`, `logistic.py`, `softmax.py`, `poisson.py` (optional)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 3: generative classifiers (week 3)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `gda.py` (LDA, QDA), `naive_bayes.py`
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 4: kernels and SVM (weeks 4-5)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `kernel_ridge.py`, `pegasos.py` (week 4), `smo.py` (week 5)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 5: decision trees (week 6)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `cart.py`, `pruning.py` (optional)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 6: ensembles (weeks 7-8)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `forest.py`, `adaboost.py` (week 7), `gbm.py` (week 8)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 7: clustering and EM (week 9)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `kmeans.py`, `gmm.py`
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 8: PCA (week 10)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `pca.py`, `ppca.py`, `kernel_pca.py` (optional)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 9: neural network (week 11)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `mlp.py`
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Week 12: buffer and exit test

- [ ] Close open tests
- [ ] Tidy the README
- [ ] Sit the closed-book derivations

## Repo layout

One package, one folder per module, with tests and notes mirroring the same
names.

```
ml-from-scratch/
  mlfs/
    core/        optim.py  gradcheck.py  numerics.py  metrics.py  splits.py  kernels.py
    linear/      ols.py  ridge.py  lasso.py
    glm/         base.py  logistic.py  softmax.py  poisson.py
    generative/  gda.py  naive_bayes.py
    svm/         kernel_ridge.py  pegasos.py  smo.py
    tree/        cart.py  pruning.py
    ensemble/    forest.py  adaboost.py  gbm.py
    mixture/     kmeans.py  gmm.py
    decomp/      pca.py  ppca.py  kernel_pca.py
    nn/          mlp.py
  tests/         one file per implementation file
  notes/         one derivation per module
  design/        one design doc per implementation file, with its walkthrough
  experiments/   one script and one figure per module
  README.md      index of modules, each with its figure and "what broke"
```

Tooling: pytest, a fixed random seed in every test, and GitHub Actions running
the suite on each push. Keep the repo public from the first commit; the commit
history is part of the evidence.

## Out of scope and stretch

Left out on purpose, because they cost weeks and teach little that Phase 2 does
not cover better:

- Production concerns: sparse inputs, multithreading, histogram-based tree
  splitting, a full scikit-learn-compatible API.
- Convolutional and recurrent networks, and any autograd engine. These belong
  to Phase 2.
- Matching scikit-learn's speed. Correctness and clarity are the goals; a 50x
  slowdown is acceptable.

Stretch items, only if a week finishes early:

- [ ] Gaussian process regression, which reuses the kernels and Cholesky solve
  from module 4.
- [ ] Hidden Markov model with forward-backward and Viterbi, a second
  application of EM.
- [ ] Second-order gradient boosting in the XGBoost style, using gradients and
  Hessians per leaf.
- [ ] L-BFGS in the optimiser module.
