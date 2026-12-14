# `mlfs/nn/mlp.py`

Status: Design
Module: 5, neural network
Derivation: `notes/nn.md` (notes 7.2 MLP, 7.4.4 Algorithm 3, 7.5
vectorisation)

## Purpose

A multi-layer perceptron classifier (notes 7.2, equation 7.39 written as
`MLP(x) = MM(σ(MM(… σ(MM(x)))))`), trained on the mean cross-entropy by
minibatch SGD with momentum. With the default one hidden layer it is the
plan's "two-layer MLP".

The network is a list of `modules.py` modules,
`Linear → ReLU → … → Linear`, followed by the `SoftmaxCrossEntropy`
loss module. This file does three things and nothing else:

1. **Chain the modules** (notes 7.4.2). The forward pass calls each
   module's `forward` in order and keeps their caches; the backward pass
   starts from `∂J/∂J = 1` at the loss module and calls each module's
   `backward` in **reverse** order, which is Algorithm 3 (7.80 to 7.84)
   for any depth. The gradient of every parameter is read from the
   modules' `grads`.
2. **Add the L2 penalty** `(α/2) Σₗ ‖W[l]‖²` on the weights (not the
   biases), whose gradient `α W[l]` is added after backprop.
3. **Hand the problem to `core.optim.SGD`.** All parameters are packed
   into one flat vector so that the existing optimiser (heavy-ball or
   Nesterov momentum, notes 7.5's minibatches) trains the network
   without a second SGD implementation. The `Objective`'s `loss(w, idx)`
   and `grad(w, idx)` unpack `w` into the modules and run the passes on
   the rows `idx`.

Callers: the tests; the Module 5 experiment (`experiments/nn_mnist.py`).

Out of scope: regression output (squared loss), a separate binary
logistic output (two classes use a 2-way softmax, which is the same
model), learning-rate schedules, early stopping, validation splits,
dropout, batch norm, other optimisers. `mlp.py` imports `modules.py`,
its own package's building blocks; no other model package is imported.

## Structures

### Notation

| Code | Notes (ch. 7) | Meaning |
|---|---|---|
| `hidden_sizes = (m,)` | `m` hidden units of the two-layer net (7.2) | One entry per hidden layer; `r = len(hidden_sizes) + 1` layers |
| `params["W1"] .. params["Wr"]` | `W[1] .. W[r]`, **transposed** (7.88) | `(n_in, n_out)` per layer |
| `params["b1"] .. params["br"]` | `b[1] .. b[r]` | `(n_out,)` per layer |
| hidden pre-activation / activation | `z[k]`, `a[k]` (7.76) | Cached inside the `Linear` and `ReLU` modules |
| `decision_function(X)` | `z[r]`, the logits `h̄θ(x)` | `(n, K)` |
| `predict_proba(X)` | `softmax(z[r])` | `(n, K)` |
| `loss_and_grad(...)[0]` | `J(θ) = (1/n) Σᵢ J⁽ⁱ⁾(θ)` plus the penalty | Mean cross-entropy (2.17) + `(α/2) Σₗ ‖W[l]‖²` |
| `loss_and_grad(...)[1]["Wk"]` | `∂J/∂W[k]` (7.81) | Plus `α W[k]` |
| `lr` | `α` (learning rate) | Per minibatch step, on the mean loss |
| `alpha` | `λ` (9.1) | Weight decay; never the notes' `α` |
| `momentum` | — | Heavy-ball coefficient; the notes mention momentum but do not define it |
| `K` (`len(classes_)`) | `k` classes (2.3) | |

### Public interface

```python
class MLPClassifier:
    def __init__(self, hidden_sizes=(128,), alpha=0.0, lr=0.05, momentum=0.9,
                 batch_size=64, n_epochs=10, nesterov=False, seed=0): ...
    def init_params(self, n_features: int, n_classes: int) -> dict[str, np.ndarray]: ...
    def loss_and_grad(self, params, X, idx) -> tuple[float, dict[str, np.ndarray]]: ...
    def fit(self, X, y) -> "MLPClassifier": ...
    def decision_function(self, X) -> np.ndarray: ...   # (n, K) logits
    def predict_proba(self, X) -> np.ndarray: ...       # (n, K)
    def predict(self, X) -> np.ndarray: ...             # (n,) labels
    def score(self, X, y) -> float: ...                 # accuracy
```

### Class and function reference

#### `MLPClassifier` (class)

A fully connected ReLU network with a softmax output, trained by
minibatch SGD with momentum on the mean cross-entropy plus an L2 penalty
on the weights. It holds its hyperparameters, and after `fit` the fitted
attributes in the table below.

- `__init__(hidden_sizes=(128,), alpha=0.0, lr=0.05, momentum=0.9,
  batch_size=64, n_epochs=10, nesterov=False, seed=0)`: stores the
  hyperparameters. `hidden_sizes` is a tuple of positive ints (an empty
  tuple gives softmax regression, a network with no hidden layer);
  `alpha ≥ 0`; `lr`, `momentum`, `batch_size`, `n_epochs`, `nesterov`
  and `seed` go to `core.optim.SGD` as they are (`seed` also seeds the
  weight initialisation). Validated in `fit` (`ValueError`).
- `init_params(n_features, n_classes)`: builds the module list for those
  sizes and returns a fresh dict of initial parameters
  `{"W1", "b1", …, "Wr", "br"}`: He-initialised weights and zero biases,
  from `seed`, so the same seed gives the same start. Used by `fit` and
  by the gradient-check tests.
- `loss_and_grad(params, X, idx)`: the objective and its gradient at an
  arbitrary `params` dict, on inputs `X` `(n, p)` and integer class
  indices `idx` `(n,)`: one forward pass, then one backward pass through
  the modules in reverse. Returns `(J, grads)` with `grads` keyed like
  `params`. This is the function the gradient checker tests against
  central differences, on every parameter. Raises `ValueError` if a key
  is missing or a shape is wrong. Needs `init_params` (or `fit`) to have
  built the modules for these sizes.
- `fit(X, y)`: checks `X` with `core.validation.check_X`, encodes `y`
  with `core.validation.encode_labels` (`K ≥ 2` required), builds and
  initialises the network, packs the parameters into one vector and
  runs `core.optim.SGD` on the `Objective` whose `loss(w, idx)` and
  `grad(w, idx)` evaluate `loss_and_grad` on rows `idx` (all rows when
  `idx is None`). Stores the fitted attributes; returns `self`. Raises
  `FloatingPointError` (from `optim`) if the loss diverges.
- `decision_function(X)`: the logits `z[r]` `(n, K)` of a forward pass
  with the fitted parameters.
- `predict_proba(X)`: `core.numerics.softmax` of the logits; rows sum
  to 1.
- `predict(X)`: `classes_[arg max]` of the logits.
- `score(X, y)`: accuracy of `predict` (`core.metrics.accuracy_score`);
  an unseen label raises `ValueError`
  (`core.validation.lookup_labels`).

#### Internal helpers

| Helper | What it does |
|---|---|
| `MLPClassifier._build(p, K)` | Creates `layers_` (`Linear`, `ReLU`, …, `Linear`), `loss_module_` and `_layout` (name, shape, offset of each parameter in the flat vector) |
| `MLPClassifier._forward(X)` | Runs `forward` of every module in order and returns the logits |
| `MLPClassifier._backward(v)` | Runs `backward` of every module in reverse, starting from `v = ∂J/∂logits`, and returns the parameter gradients by name |
| `MLPClassifier._set_params(params)` | Puts each array of a params dict into its `Linear` module, after checking keys and shapes |
| `MLPClassifier._pack(params)` | Flattens a params dict into one vector, in `_layout` order |
| `MLPClassifier._unpack(w)` | Splits a flat vector into a params dict of **views** (reshapes of slices, no copy) |
| `MLPClassifier._check_fitted()` | Raises `RuntimeError` if `params_` is not set |
| `MLPClassifier._validate()` | Checks the hyperparameters (`ValueError`) |

### Classes and data structures

Fitted attributes:

| Field | Type | Meaning |
|---|---|---|
| `classes_` | `(K,)` | The sorted labels; dtype kept |
| `n_features_in_` | int | `p` |
| `params_` | dict of arrays | `{"W1": (p, m₁), "b1": (m₁,), …, "Wr": (m_{r−1}, K), "br": (K,)}`, copies |
| `loss_curve_` | `(n_epochs + 1,)` float | Full-training-set objective at the start and after every epoch (`OptimResult.loss_history`) |
| `n_iter_` | int | Epochs run |
| `layers_` | list | The `Linear` and `ReLU` modules, in forward order |
| `loss_module_` | `SoftmaxCrossEntropy` | The loss module |

Parameter layout in the flat vector: `W1, b1, W2, b2, …, Wr, br`, each
flattened in C order. `_unpack` returns views, so `_set_params(_unpack(w))`
costs no copy; the optimiser's next step creates a new `w` and the views
are set again.

### Contracts

- Inputs are not modified; `X` is copied by `check_X`.
- Labels may be any sortable type; `fit` needs at least two classes.
- The objective is a **mean** over the examples in the batch, plus the
  penalty, as every `optim` objective in this repo. So `lr` is the step
  on a mean loss, and the gradient scale does not depend on
  `batch_size`.
- Bias terms are not penalised.
- Reproducible: the same `seed` gives the same initial weights, the same
  minibatch order and the same fitted parameters.
- No sample loops: each minibatch is one forward and one backward pass
  over a `(batch_size, ·)` array.

### Dependencies

NumPy; `mlfs.nn.modules` (`Linear`, `ReLU`, `SoftmaxCrossEntropy`);
`mlfs.core.optim` (`Objective`, `SGD`); `mlfs.core.validation`
(`check_X`, `encode_labels`, `lookup_labels`); `mlfs.core.numerics`
(`softmax`); `mlfs.core.metrics` (`accuracy_score`). No other model
package.

## Tests

`tests/test_mlp.py`.

1. **Gradient check on every parameter** with `core.gradcheck.check_grads`
   at `1e-7`, for networks with one and two hidden layers, with
   `alpha = 0` and `alpha = 0.1`, at random (not trained) parameters,
   on a small data set (`n = 20`, `p = 4`, `K = 3`). Inputs are chosen
   so no hidden pre-activation is within `1e-4` of 0 (the ReLU kink),
   which the test asserts before checking.
2. **Agreement with scikit-learn's forward pass.** With the same weights
   copied into a fitted `sklearn.neural_network.MLPClassifier`
   (`activation="relu"`, `coefs_` and `intercepts_` overwritten; `K = 3`
   so scikit-learn also uses a softmax output), `predict_proba` agrees
   to `1e-12`, and our `alpha = 0` loss equals `log_loss` of those
   probabilities to `1e-12`. scikit-learn stores weights as
   `(n_in, n_out)`, the same row convention.
3. **Invariant: training lowers the loss.** On the `multi_data` fixture
   `loss_curve_[-1] < loss_curve_[0]`, and with a small `lr` and full
   batches (`batch_size = n`, `momentum = 0`) the curve never increases.
4. **It learns a non-linear boundary.** On concentric circles a
   one-hidden-layer net reaches 95% training accuracy, which no linear
   classifier can (the test also shows `hidden_sizes=()` stays near
   chance).
5. **Small real data.** On scikit-learn's bundled `load_digits` (8×8
   digits, no download), above 95% test accuracy on a 25% split in a few
   seconds. MNIST itself is the experiment, not a unit test.
6. **Behaviour.** Same seed gives identical `params_`; string labels
   round-trip; one class, bad hyperparameters and wrong feature count
   raise `ValueError`; `predict` before `fit` raises `RuntimeError`;
   `predict_proba` rows sum to 1; inputs are not modified;
   `len(loss_curve_) == n_epochs + 1`.

## Code walkthrough

*Added after implementation.*
