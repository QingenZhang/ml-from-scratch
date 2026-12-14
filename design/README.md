# Design docs

One design doc per implementation file, written **before** the code and
finished **after** it.

## The convention

1. **Before implementing**, copy [`TEMPLATE.md`](TEMPLATE.md) to
   `design/<package>/<file>.md`, mirroring the source path. For example,
   `mlfs/core/optim.py` is designed in `design/core/optim.md`.
2. Fill in **Purpose** and **Structures**: what the file is for, and the
   classes, data structures and interfaces it will expose. This is the
   contract the code and its tests are written against.
   - **Explain every class and every function.** Structures includes a
     **Class and function reference** with one entry per public class
     (what it is, what it holds, what each method does) and per public
     function (what it does, its arguments, what it returns, what it
     raises). Private helpers (names starting with `_`) get one line each
     in an **Internal helpers** table. A reader should be able to use the
     file from this section alone, without opening the code.
3. **Implement** the file and its tests.
4. **After implementing**, add the **Code walkthrough** section to the same
   doc: how the code actually works, routine by routine, and anything that
   changed from the original design and why.

A pull request that adds or substantially changes an implementation file
should include its design doc. A pull request that adds, removes or
renames a class or function updates its reference entry in the same
change.

## How this differs from `notes/`

| Folder | Answers | Written by |
|---|---|---|
| `notes/` | The maths: objective, gradient or update rule, convergence argument | By hand, never AI-written (see `BUILD_PLAN.md`) |
| `design/` | The code: what each file exposes, how its pieces fit, how it works | Anyone, including AI |

A design doc should link to its module's note rather than repeat the
derivation.

## Conventions across modules

**Notation.** Code follows scikit-learn's names; the notes (CS229) use their
own symbols. Each design doc has a short **Notation** table mapping one to
the other, for the understanding gate's trace step. The common ones:

| Code | Notes | Note |
|---|---|---|
| `p` (features) | `d` | |
| `coef_`, `intercept_` | `θ₁..θ_d`, `θ₀` | Docs for closed-form models write β for the slope |
| `lr` | `α` (learning rate) | With averaged losses, the notes' batch `α` is `lr / n` |
| `alpha` (penalty) | `λ` (9.1) | Never the notes' `α` |
| `alpha` (naive Bayes) | the `1` of Laplace smoothing (4.2.1) | A pseudo-count, not a penalty; `alpha = 1` is Laplace |
| `priors_` | `p(y)`; `φ` for two classes (4.1, 4.2) | Class priors of the generative classifiers |
| `dual_coef_` (kernel ridge) | `β` (5.6) | `θ = Σᵢ βᵢφ(x⁽ⁱ⁾)` |
| `alphas_` (SVM) | `α` (6.6) | Dual variables; never a penalty |
| `coef_`, `intercept_` (SVM) | `w`, `b` (6.2) | SVMs keep `b` separate (no `x₀ = 1`) |
| `gamma` (RBF kernel) | `1/(2σ²)` (5.4) | |
| `n_clusters` | `k` (ch. 10) | |
| `cluster_centers_`, `labels_` | `μ₁..μ_k`, `c⁽ⁱ⁾` (ch. 10) | Labels count from 0, the notes from 1 |
| `inertia_` | `J(c, μ)`, the distortion (ch. 10) | A sum over examples, as in the notes and scikit-learn |
| `weights_`, `means_`, `covariances_` (GMM) | `φ`, `μ`, `Σ` (11.1) | |
| `predict_proba` (GMM) | `w_j⁽ⁱ⁾` (11.1) | Responsibilities |
| `score`, `lower_bound_` (GMM) | `ℓ(θ)/n` (11.1) | An average, as in scikit-learn; the notes' `ℓ` is a sum |
| `components_` (PCA) | `u₁..u_k` (ch. 12) | Rows; signs fixed so each row's largest entry is positive |
| `explained_variance_` (PCA) | eigenvalues `λⱼ` of `Σ` (ch. 12) | Divided by `n`: scikit-learn's times `(n − 1)/n` |
| `components_`, `mixing_` (ICA) | `W`, `A = W⁻¹` (ch. 13) | Act on centred data; `W` includes the whitening matrix |
| `score`, `log_likelihood_history_` (ICA) | `ℓ(W)/n` (13.3) | An average, like the GMM's |

**Losses are averages, except where scikit-learn says otherwise.** Every
`optim` objective is an average over samples. Penalty strengths follow
scikit-learn so tests can compare directly, which means their scale
differs between models:

| Model | Objective | `alpha` relative to an averaged loss |
|---|---|---|
| `linear.Ridge` | `‖y − Xβ‖² + α‖β‖²` (sum) | `n` times larger |
| `linear.Lasso` | `(1/2n)‖y − Xβ‖² + α‖β‖₁` (average) | same |
| `glm.LogisticRegression`, `glm.SoftmaxRegression` | `mean NLL + (α/2)‖θ‖²` (average) | same; scikit-learn's is `n` times larger (`α_sk = α·n`, `C = 1/(α·n)`) |
| `glm.PoissonRegression` | `mean NLL + (α/2)‖θ‖²` (average) | same; equal to scikit-learn's `PoissonRegressor` `alpha` |
| `glm.GaussianRegression` | `(1/2n)‖y − Xθ‖² + (α/2)‖θ‖²` (average, up to a constant) | same; `linear.Ridge` and scikit-learn's `Ridge` take `α·n` |
| `nn.MLPClassifier` | `mean CE + (α/2) Σₗ ‖W[l]‖²` (average; biases not penalised) | same; scikit-learn's `MLPClassifier` divides its `alpha` by the batch size (`α_sk = α·batch_size`) |

The generative classifiers (Module 3) have no loss to penalise; their
knobs act on the fitted estimates and follow scikit-learn exactly:

| Model | Knob | Effect |
|---|---|---|
| `generative.LDA` | `shrinkage = s` | `Σ ← (1 − s)Σ + s·(tr Σ / p)·I` (`LinearDiscriminantAnalysis(solver="lsqr")`) |
| `generative.QDA` | `reg_param = r` | `Σₖ ← (1 − r)Σₖ + r·I` (`QuadraticDiscriminantAnalysis`) |
| `generative.BernoulliNB`, `generative.MultinomialNB` | `alpha` | Pseudo-count added to every feature value's count (no clipping at `1e-10`, unlike scikit-learn) |

The kernel models and SVMs (Module 4):

| Model | Objective | Knob relative to an averaged loss |
|---|---|---|
| `svm.KernelRidge` | `½‖y − Kβ‖² + (α/2)βᵀKβ` (sum) | `alpha` is `n` times larger; equal to scikit-learn's `KernelRidge` `alpha` |
| `svm.SVC` | `½‖w‖² + C Σᵢ ξᵢ` (6.7, sum) | `C` as in the notes and scikit-learn; `λ = 1/(nC)` on the averaged hinge objective |
| `svm.PegasosSVM` | `(α/2)‖w‖² + mean hinge` (average) | `alpha = λ = 1/(nC)` |

Covariances are the notes' maximum-likelihood estimates (divided by `n`
or `nₖ`), not the unbiased ones.

Later modules add their rows here rather than starting a second table.

### Test file names

Each implementation file `mlfs/<package>/<file>.py` is tested in
`tests/test_<file>.py`, because pytest cannot collect two test files with
the same name, and the short form reads best. The rules, in order:

1. **File name used in more than one package** (today: `base.py` in
   `linear`, `glm`, `generative`, `svm`, `mixture` and `decomp`): `tests/test_<package>_<file>.py`, for every
   package, e.g. `test_linear_base.py`, `test_glm_base.py`, `test_generative_base.py`,
   `test_svm_base.py`, `test_mixture_base.py`, `test_decomp_base.py`. When a new
   file reuses an existing name, rename the existing test file to the
   prefixed form in the same pull request.
2. **Experiment script** `experiments/<script>.py`:
   `tests/test_experiment_<script>.py`, e.g.
   `test_experiment_linear_double_descent.py`.
3. **A check that spans a whole package** rather than one file:
   `tests/test_<package>_<topic>.py`, e.g. `test_linear_cross_val.py`.
4. Otherwise: `tests/test_<file>.py`.

Shared fixtures live in `tests/conftest.py`, grouped by module.

**scikit-learn versions.** Tests build `LogisticRegression` through the
`sk_logistic` fixture in `tests/conftest.py`, which passes `C` or `alpha`
depending on the installed version (`C` is deprecated in 1.10 and removed
in 1.14).

## Index

| Source file | Design doc | Walkthrough |
|---|---|---|
| `mlfs/core/gradcheck.py` | [core/gradcheck.md](core/gradcheck.md) | Done |
| `mlfs/core/optim.py` | [core/optim.md](core/optim.md) | Done |
| `mlfs/core/numerics.py` | [core/numerics.md](core/numerics.md) | Done |
| `mlfs/core/metrics.py` | [core/metrics.md](core/metrics.md) | Done |
| `mlfs/core/splits.py` | [core/splits.md](core/splits.md) | Done |
| `mlfs/core/kernels.py` | [core/kernels.md](core/kernels.md) | Done |
| `mlfs/core/validation.py` | [core/validation.md](core/validation.md) | Done |
| `mlfs/linear/base.py` | [linear/base.md](linear/base.md) | Done |
| `mlfs/linear/ols.py` | [linear/ols.md](linear/ols.md) | Done |
| `mlfs/linear/lms.py` | [linear/lms.md](linear/lms.md) | Done |
| `mlfs/linear/ridge.py` | [linear/ridge.md](linear/ridge.md) | Done |
| `mlfs/linear/lasso.py` | [linear/lasso.md](linear/lasso.md) | Done |
| `mlfs/linear/lwr.py` | [linear/lwr.md](linear/lwr.md) | Done |
| `experiments/linear_double_descent.py` | [experiments/linear_double_descent.md](experiments/linear_double_descent.md) | Done |
| `mlfs/glm/base.py` | [glm/base.md](glm/base.md) | Done |
| `mlfs/glm/logistic.py` | [glm/logistic.md](glm/logistic.md) | Done |
| `mlfs/glm/softmax.py` | [glm/softmax.md](glm/softmax.md) | Done |
| `mlfs/glm/poisson.py` (optional) | [glm/poisson.md](glm/poisson.md) | Done |
| `mlfs/glm/gaussian.py` | [glm/gaussian.md](glm/gaussian.md) | Done |
| `experiments/glm_newton_vs_gd.py` | [experiments/glm_newton_vs_gd.md](experiments/glm_newton_vs_gd.md) | Done |
| `mlfs/generative/base.py` | [generative/base.md](generative/base.md) | Done |
| `mlfs/generative/gda.py` | [generative/gda.md](generative/gda.md) | Done |
| `mlfs/generative/naive_bayes.py` | [generative/naive_bayes.md](generative/naive_bayes.md) | Done |
| `experiments/generative_learning_curve.py` | [experiments/generative_learning_curve.md](experiments/generative_learning_curve.md) | Done |
| `mlfs/svm/base.py` | [svm/base.md](svm/base.md) | Done |
| `mlfs/svm/kernel_ridge.py` | [svm/kernel_ridge.md](svm/kernel_ridge.md) | Done |
| `mlfs/svm/pegasos.py` (optional) | [svm/pegasos.md](svm/pegasos.md) | Done |
| `mlfs/svm/smo.py` | [svm/smo.md](svm/smo.md) | Done |
| `experiments/svm_decision_boundary.py` | [experiments/svm_decision_boundary.md](experiments/svm_decision_boundary.md) | Done |
| `mlfs/nn/modules.py` | [nn/modules.md](nn/modules.md) | Done |
| `mlfs/nn/mlp.py` | [nn/mlp.md](nn/mlp.md) | Done |
| `experiments/nn_mnist.py` | [experiments/nn_mnist.md](experiments/nn_mnist.md) | Done |
| `mlfs/mixture/base.py` | [mixture/base.md](mixture/base.md) | Done |
| `mlfs/mixture/kmeans.py` | [mixture/kmeans.md](mixture/kmeans.md) | Done |
| `experiments/mixture_kmeans.py` | [experiments/mixture_kmeans.md](experiments/mixture_kmeans.md) | Done |
| `mlfs/mixture/gmm.py` | [mixture/gmm.md](mixture/gmm.md) | Done |
| `experiments/mixture_em.py` | [experiments/mixture_em.md](experiments/mixture_em.md) | Done |
| `mlfs/decomp/base.py` | [decomp/base.md](decomp/base.md) | Done |
| `mlfs/decomp/pca.py` | [decomp/pca.md](decomp/pca.md) | Done |
| `mlfs/decomp/ica.py` | [decomp/ica.md](decomp/ica.md) | Done |
| `experiments/decomp_pca_ica.py` | [experiments/decomp_pca_ica.md](experiments/decomp_pca_ica.md) | Done |
