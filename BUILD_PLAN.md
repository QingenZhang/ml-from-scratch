# Phase 1 build plan

Nine modules in twelve weeks, January to March 2027: each classical algorithm
derived on paper, implemented in NumPy, and verified against a reference
implementation.

This file is the tracker for Phase 1. Tick a box when its step is done, and
update the status table in the same commit as the work. It was migrated from
the "Phase 1 repo plan" tab of the ML Master's study plan; from now on this
file is the version to keep up to date.

## Status

Last updated: 14 Dec 2026.

| # | Module | Weeks | Status |
|---|---|---|---|
| 0 | Shared utilities (`core`) | 1 | Done: `gradcheck`, `optim`, `numerics`, `metrics`, `splits`, `kernels` |
| 1 | Linear regression (`linear`) | 1 | Code, tests and figure done; derivation, gate and "what surprised you" remain (Troy) |
| 2 | GLMs (`glm`) | 2 | Code, tests and figure done; derivation, gate and "what surprised you" remain (Troy) |
| 3 | Generative classifiers (`generative`) | 3 | Code, tests and figure done; derivation, gate and "what surprised you" remain (Troy) |
| 4 | Kernels and SVM (`svm`) | 4-5 | Code, tests and figure done; derivation, gate and "what surprised you" remain (Troy) |
| 5 | Neural network (`nn`) | 6 | Code, tests and figure done; derivation, gate and "what surprised you" remain (Troy) |
| 6 | Decision trees (`tree`) | 7 | Not started |
| 7 | Ensembles (`ensemble`) | 8-9 | Not started |
| 8 | Clustering and EM (`mixture`) | 10 | Code, tests and figures done (k-means, GMM by EM); derivation, gate and "what surprised you" remain (Troy) |
| 9 | PCA and ICA (`decomp`) | 11 | Code, tests and figure done (PCA, ICA); derivation, gate and "what surprised you" remain (Troy) |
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

The main notes are the CS229 lecture notes by Tengyu Ma and Andrew Ng,
[cs229.stanford.edu/main_notes.pdf](https://cs229.stanford.edu/main_notes.pdf)
(the version dated 23 August 2026). Section numbers in this file refer to
that version. The PDF is not committed here, because it is Stanford's
course material and this repo is public.

The order follows dependency, and for the modules the main notes cover it
follows the notes' chapter order: linear regression, logistic regression and
GLMs, generative classifiers, kernels and SVM, deep learning, then k-means, EM,
PCA and ICA. Each module reuses the optimisers or ideas of the ones above it.
The neural network comes straight after SVM because it needs only softmax
(module 2) and `gradcheck`, and putting backprop in week 6 keeps the exit-test
derivation out of the end-of-term squeeze.

The main notes (CS229) do not cover decision trees or ensembles. For modules 6
and 7, read *The Elements of Statistical Learning* chapters 9.2 (trees), 10
(boosting) and 15 (random forests) instead.

Items marked optional are cut first if a module overruns.

| # | Module | What to implement | How | Verification |
|---|---|---|---|---|
| 1 | Linear regression | OLS, ridge, lasso; locally weighted regression (optional) | OLS four ways: LMS by batch and stochastic gradient descent (notes 1.1) using `optim`, then normal equations, QR and SVD, and compare conditioning. Ridge in closed form. Lasso by coordinate descent with soft-thresholding. Optional: locally weighted linear regression (notes 1.4) | Coefficients match scikit-learn to 1e-6 (LMS to a looser stated tolerance). Lasso path: coefficients hit exactly zero as the penalty grows |
| 2 | GLMs | Logistic, softmax and Poisson regression | One exponential-family base class with a link function. Fit by gradient descent first, then Newton's method (IRLS), and compare iteration counts | Gradient check. Newton converges in under 10 iterations on well-conditioned data. Log-likelihood never decreases |
| 3 | Generative classifiers | Gaussian discriminant analysis (LDA, QDA), naive Bayes with both event models | Closed-form maximum likelihood. Work in log space throughout. Naive Bayes in the Bernoulli and the multinomial event models (notes 4.2.2), with Laplace smoothing | LDA's decision boundary is linear and matches scikit-learn. Learning-curve plot against logistic regression on small samples |
| 4 | Kernels and SVM | Kernel ridge regression, kernel SVM; linear SVM by Pegasos (optional) | Kernel ridge in closed form first (the notes' kernelised LMS, 5.3). Kernel SVM in the dual by simplified SMO (notes 6.8), with RBF and polynomial kernels. Optional: linear SVM in the primal by subgradient descent (Pegasos), which the notes do not cover | Every Gram matrix is symmetric positive semi-definite (notes 5.4). KKT conditions hold at the solution to tolerance. Support-vector set and accuracy agree with scikit-learn's SVC on small data |
| 5 | Neural network | Two-layer MLP built from modules with manual backprop | Each layer is a module with a forward function and a backward function (notes 7.4.3): linear, ReLU, and softmax cross-entropy. The MLP chains forward calls and runs the backward functions in reverse. Minibatch SGD with momentum, vectorised over examples (notes 7.5) | Gradient check on every module and every parameter to 1e-7 relative error. Above 97% test accuracy on MNIST |
| 6 | Decision trees | CART for classification and regression | Recursive greedy splitting on Gini, entropy and variance. Sort each feature once per node and scan thresholds. Depth and minimum-leaf stopping, then cost-complexity pruning | Identical splits to scikit-learn on small datasets without ties. Training error reaches zero when grown without limits |
| 7 | Ensembles | Random forest, gradient boosting; AdaBoost (optional) | Forest: bootstrap plus per-split feature subsampling, with out-of-bag error. Gradient boosting: fit trees to negative gradients for squared and logistic loss, with shrinkage. Derive AdaBoost on paper as gradient boosting with exponential loss; implementing it on stumps is optional | Out-of-bag error tracks held-out error. Boosting's training loss is monotone at small learning rates. If built, AdaBoost's training error falls geometrically |
| 8 | Clustering and EM | k-means, Gaussian mixture model | k-means with k-means++ seeding. GMM by EM with full covariances, log-sum-exp responsibilities and a covariance floor | k-means inertia and the EM log-likelihood never decrease. Log-likelihood matches scikit-learn from the same initialisation |
| 9 | PCA and ICA | PCA; ICA, probabilistic PCA and kernel PCA (all optional) | PCA by eigendecomposition of the covariance and by SVD of the centred data; confirm they agree (notes 12). Optional: ICA by stochastic gradient ascent on the log-likelihood with a sigmoid CDF (notes 13.3); probabilistic PCA by EM, which repeats module 8's EM; kernel PCA with the centred Gram matrix | Components orthonormal. Explained variance matches scikit-learn. Components match up to sign. ICA recovers mixed sources up to permutation and scale |

Module 5 is the bridge to Phase 2 and covers the backprop derivation in the
Phase 1 exit test. Its module-with-backward-function design is the shape a
Phase 2 autograd engine generalises.

Module 1's figure is a bias-variance and double-descent plot (notes 8.1 and
8.2): test error of minimum-norm least squares as the number of features passes
the number of samples, with and without a ridge penalty. It needs only module 1
code.

Datasets: synthetic data for every correctness test, then California housing
for regression, MNIST or Fashion-MNIST for classification, and one tabular set
such as UCI Adult for the trees and ensembles.

## Schedule

Twelve weeks from Monday 4 January to Sunday 28 March 2027. The two hardest
modules, SVM and ensembles, get two weeks each, and the last week is buffer.
The neural network moved from week 11 to week 6 (12 Dec 2026) to follow the
notes; trees, ensembles, clustering and PCA each moved one week later.

| Week | Starts | Module | Note |
|---|---|---|---|
| 1 | 4 Jan | Shared utilities, then linear regression | Build the gradient checker and optimisers first; everything later depends on them |
| 2 | 11 Jan | GLMs | |
| 3 | 18 Jan | Generative classifiers | Light week; use the slack to catch up |
| 4-5 | 25 Jan | Kernels and SVM | Week 4: kernel ridge, then Pegasos if time allows. Week 5: SMO |
| 6 | 8 Feb | Neural network | Read notes chapter 7 first |
| 7 | 15 Feb | Decision trees | Reading: ESL 9.2 |
| 8-9 | 22 Feb | Ensembles | Week 8: random forest, then AdaBoost if time allows. Week 9: gradient boosting. Reading: ESL 10 and 15 |
| 10 | 8 Mar | Clustering and EM | |
| 11 | 15 Mar | PCA and ICA | |
| 12 | 22 Mar | Buffer and exit test | Close open tests, tidy the README, then sit the closed-book derivations |

The problem sets run in parallel and should lead the code by a few days: do the
derivation questions on a topic before implementing it. If a module overruns by
more than a week, cut its optional parts (locally weighted regression, Poisson
regression, Pegasos, pruning, AdaBoost, ICA, probabilistic PCA, kernel PCA)
before cutting a later module.

## Checklist

### Module 0: shared utilities (week 1)

- [x] `gradcheck`: central-difference gradient against the analytic one,
  reporting relative error. Used by modules 1, 2, 4, 5 and 7.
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
- [x] `validation`: shared input checks (`check_X`, `check_Xy`), the ones
  column (`add_intercept`) and label encoding (`encode_labels`), so no model
  package imports another. Added 12 Dec 2026.
  Design: [`design/core/validation.md`](design/core/validation.md).
- [x] Tooling: pytest, a fixed random seed in every test, and GitHub Actions
  running the suite on each push.

### Module 1: linear regression (week 1)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_<file>.py`
- [x] Design doc (`design/`): purpose and structures.
  Design: [`base`](design/linear/base.md), [`ols`](design/linear/ols.md), [`lms`](design/linear/lms.md),
  [`ridge`](design/linear/ridge.md), [`lasso`](design/linear/lasso.md),
  [`lwr`](design/linear/lwr.md) (optional)
- [x] Implement: `lms.py` (batch and stochastic gradient descent), `ols.py`
  (normal equations, QR, SVD), `ridge.py`, `lasso.py`, `lwr.py` (optional),
  plus `base.py` (shared plumbing)
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment: bias-variance and double-descent figure in `experiments/`:
  [`linear_double_descent.py`](experiments/linear_double_descent.py),
  [figure](experiments/linear_double_descent.png),
  [design](design/experiments/linear_double_descent.md)
- [ ] Record what surprised you

### Module 2: GLMs (week 2)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_<file>.py` (`tests/test_glm_base.py` for `base.py`;
  naming rule in [`design/README.md`](design/README.md#test-file-names))
- [x] Design doc (`design/`): purpose and structures.
  Design: [`base`](design/glm/base.md), [`logistic`](design/glm/logistic.md),
  [`softmax`](design/glm/softmax.md), [`poisson`](design/glm/poisson.md),
  [`gaussian`](design/glm/gaussian.md) (OLS as a GLM, matched against `linear` OLS)
  (optional), and the experiment
  [`glm_newton_vs_gd`](design/experiments/glm_newton_vs_gd.md)
- [x] Implement: `base.py`, `logistic.py`, `softmax.py`, `poisson.py` (optional)
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment (figure in `experiments/`): GD against Newton, iterations
  and loss evaluations against conditioning:
  [`glm_newton_vs_gd.py`](experiments/glm_newton_vs_gd.py),
  [figure](experiments/glm_newton_vs_gd.png),
  [design](design/experiments/glm_newton_vs_gd.md)
- [ ] Record what surprised you

### Module 3: generative classifiers (week 3)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_gda.py`, `tests/test_naive_bayes.py` and
  `tests/test_generative_base.py`
- [x] Design doc (`design/`): purpose and structures.
  Design: [`base`](design/generative/base.md), [`gda`](design/generative/gda.md),
  [`naive_bayes`](design/generative/naive_bayes.md), and the experiment
  [`generative_learning_curve`](design/experiments/generative_learning_curve.md)
- [x] Implement: `gda.py` (LDA, QDA), `naive_bayes.py` (Bernoulli and
  multinomial event models), plus `base.py` (Bayes' rule in log space)
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment (figure in `experiments/`): learning curves of GDA against
  logistic regression on Gaussian, Poisson and exponential features:
  [`generative_learning_curve.py`](experiments/generative_learning_curve.py),
  [figure](experiments/generative_learning_curve.png),
  [design](design/experiments/generative_learning_curve.md)
- [ ] Record what surprised you

### Module 4: kernels and SVM (weeks 4-5)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_kernel_ridge.py`, `tests/test_pegasos.py`,
  `tests/test_smo.py`, `tests/test_svm_base.py` and
  `tests/test_svm_gram.py` (every Gram matrix symmetric PSD)
- [x] Design doc (`design/`): purpose and structures.
  Design: [`base`](design/svm/base.md), [`kernel_ridge`](design/svm/kernel_ridge.md),
  [`pegasos`](design/svm/pegasos.md) (optional), [`smo`](design/svm/smo.md),
  and the experiment [`svm_decision_boundary`](design/experiments/svm_decision_boundary.md)
- [x] Implement: `kernel_ridge.py` (closed form and the notes' kernelised
  LMS), `pegasos.py` (optional) (week 4), `smo.py` (dual SMO with the
  maximal-violating-pair rule and the simplified random rule) (week 5),
  plus `base.py` (labels, hinge objective, kernel parameters)
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment (figure in `experiments/`): the RBF SVM's boundary,
  margins and support vectors over a grid of `γ` and `C`:
  [`svm_decision_boundary.py`](experiments/svm_decision_boundary.py),
  [figure](experiments/svm_decision_boundary.png),
  [design](design/experiments/svm_decision_boundary.md)
- [ ] Record what surprised you

### Module 5: neural network (week 6)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_modules.py` and `tests/test_mlp.py`
- [x] Design doc (`design/`): purpose and structures.
  Design: [`modules`](design/nn/modules.md), [`mlp`](design/nn/mlp.md), and the
  experiment [`nn_mnist`](design/experiments/nn_mnist.md)
- [x] Implement: `modules.py` (linear, ReLU and softmax cross-entropy, each
  with forward and backward), `mlp.py`
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment (figure in `experiments/`): momentum against plain SGD,
  and test accuracy against hidden width on MNIST (97.9% at 256 units):
  [`nn_mnist.py`](experiments/nn_mnist.py),
  [figure](experiments/nn_mnist.png),
  [design](design/experiments/nn_mnist.md)
- [ ] Record what surprised you

### Module 6: decision trees (week 7)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `cart.py`, `pruning.py` (optional)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 7: ensembles (weeks 8-9)

- [ ] Derive (`notes/`)
- [ ] Specify the tests
- [ ] Design doc (`design/`): purpose and structures
- [ ] Implement: `forest.py`, `adaboost.py` (optional) (week 8), `gbm.py`
  (week 9)
- [ ] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [ ] Experiment (figure in `experiments/`)
- [ ] Record what surprised you

### Module 8: clustering and EM (week 10)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_kmeans.py`, `tests/test_gmm.py` and
  `tests/test_mixture_base.py`
- [x] Design doc (`design/`): purpose and structures.
  Design: [`base`](design/mixture/base.md) (k-means++ and random starts,
  shared by both models), [`kmeans`](design/mixture/kmeans.md),
  [`gmm`](design/mixture/gmm.md), and the experiments
  [`mixture_kmeans`](design/experiments/mixture_kmeans.md) and
  [`mixture_em`](design/experiments/mixture_em.md)
- [x] Implement: `kmeans.py` (Lloyd's algorithm with k-means++ seeding and
  restarts), `gmm.py` (EM with full covariances, log-sum-exp
  responsibilities and a covariance floor), both matching scikit-learn
  from the same start
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment (figure in `experiments/`): k-means' `J` per iteration
  and its local optima from random against k-means++ starts
  ([`mixture_kmeans.py`](experiments/mixture_kmeans.py),
  [figure](experiments/mixture_kmeans.png),
  [design](design/experiments/mixture_kmeans.md)); EM step by step
  against k-means on elongated clusters, with `ℓ` per iteration
  ([`mixture_em.py`](experiments/mixture_em.py),
  [figure](experiments/mixture_em.png),
  [design](design/experiments/mixture_em.md))
- [ ] Record what surprised you

### Module 9: PCA and ICA (week 11)

- [ ] Derive (`notes/`)
- [x] Specify the tests: the Tests section of each design doc below, to
  become `tests/test_pca.py`, `tests/test_ica.py` and
  `tests/test_decomp_base.py`
- [x] Design doc (`design/`): purpose and structures.
  Design: [`base`](design/decomp/base.md) (normalising, covariance,
  eigenvectors and whitening, shared by both models),
  [`pca`](design/decomp/pca.md), [`ica`](design/decomp/ica.md), and the
  experiment [`decomp_pca_ica`](design/experiments/decomp_pca_ica.md)
- [x] Implement: `pca.py` (SVD and the notes' eigendecomposition
  solvers, optional scaling and whitening, matching scikit-learn),
  `ica.py` (the notes' Bell and Sejnowski maximum-likelihood rule, with
  whitening and mini-batches; separates what scikit-learn's `FastICA`
  separates). Not built: `ppca.py` and `kernel_pca.py` (optional, not in
  the notes)
- [x] Code walkthrough added to the design doc
- [ ] Understanding gate: trace, rebuild, predict
- [x] Experiment (figure in `experiments/`): PCA's against ICA's
  directions, the cocktail party, and which sources the sigmoid density
  can separate ([`decomp_pca_ica.py`](experiments/decomp_pca_ica.py),
  [figure](experiments/decomp_pca_ica.png),
  [design](design/experiments/decomp_pca_ica.md))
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
    core/        optim.py  gradcheck.py  numerics.py  metrics.py  splits.py  kernels.py  validation.py
    linear/      base.py  lms.py  ols.py  ridge.py  lasso.py  lwr.py
    glm/         base.py  logistic.py  softmax.py  poisson.py
    generative/  gda.py  naive_bayes.py
    svm/         kernel_ridge.py  pegasos.py  smo.py
    tree/        cart.py  pruning.py
    ensemble/    forest.py  adaboost.py  gbm.py
    mixture/     kmeans.py  gmm.py
    decomp/      pca.py  ica.py  ppca.py  kernel_pca.py
    nn/          modules.py  mlp.py
  tests/         one file per implementation file (naming rule in design/README.md)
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
- Convolutional and recurrent networks, residual blocks and layer norm (notes
  7.3), and any autograd engine. These belong to Phase 2.
- The rest of the main notes after chapter 13: variational autoencoders,
  diffusion, foundation models, LLMs and reinforcement learning. These belong to
  Phase 2 or later.
- Matching scikit-learn's speed. Correctness and clarity are the goals; a 50x
  slowdown is acceptable.

Stretch items, only if a week finishes early:

- [ ] Gaussian process regression, which reuses the kernels and Cholesky solve
  from module 4.
- [ ] Perceptron (notes 2.2), as a contrast with logistic regression.
- [ ] Hidden Markov model with forward-backward and Viterbi, a second
  application of EM.
- [ ] Second-order gradient boosting in the XGBoost style, using gradients and
  Hessians per leaf.
- [ ] L-BFGS in the optimiser module.
