# `mlfs/nn/modules.py`

Status: Walkthrough done
Module: 5, neural network
Derivation: `notes/nn.md` (notes 7.3 modules, 7.4.2 strategy, 7.4.3
backward functions, 7.5 vectorisation)

## Purpose

The building blocks of the Module 5 network, each written the way notes
7.4.2 describes a module: a **forward** function that maps its input
`u[i−1]` to its output `u[i]` and remembers what it needs, and a
**backward** function `B[Mᵢ, u[i−1]]` that maps `∂J/∂u[i]` (the gradient
arriving from above) to `∂J/∂u[i−1]` (the gradient handed further down),
filling in `∂J/∂θ[i]` for its own parameters on the way (equations B1 and
B2). Nothing here knows about the network as a whole; `mlp.py` chains the
modules.

Three modules, exactly the ones the plan names:

- `Linear`: the matrix-multiplication module `MM_{W,b}` (7.38), with
  backward functions (7.67), (7.69) and (7.70).
- `ReLU`: the element-wise activation `σ(z) = max(z, 0)`, with backward
  function (7.73).
- `SoftmaxCrossEntropy`: the loss module, mean cross-entropy of the
  softmax of the logits, with backward function (7.75).

All three are **vectorised over examples** in the row convention of notes
7.5 (equation 7.88): a batch is an `(n, ·)` array with one example per
row, so `MM` computes `Z = A W + b` with `W` of shape `(n_in, n_out)`,
the transpose of the notes' `W ∈ R^{n_out × n_in}` of 7.2 to 7.4.

Callers: `mlp.py`; the tests, which gradient-check every module on its
own; the Module 5 experiment through `mlp.py`.

Out of scope: other activations (sigmoid, tanh, GELU), layer norm,
convolution and residual blocks (notes 7.3, left to Phase 2), dropout,
any autograd or computation graph (each module's backward is hand
written), and float32. A module holds one batch's cache at a time, so a
module object is used in one forward/backward pass at a time.

## Structures

### Notation

| Code | Notes (ch. 7) | Meaning |
|---|---|---|
| `forward(z)` | `Mᵢ(u[i−1])` (F) | Module output for a batch |
| `backward(v)` | `B[Mᵢ, u[i−1]](v)` (7.61), (B1) | Gradient with respect to the module input |
| `v` | `∂J/∂u[i]` | Upstream gradient, same shape as the module output |
| `grads[name]` | `∂J/∂θ[i]` = `B[Mᵢ, θ[i]](v)` (B2) | Gradient of each parameter, same shape as the parameter |
| `Linear.params["W"]` | `W` of `MM_{W,b}` (7.38), **transposed** | `(n_in, n_out)`: rows in, columns out (7.88) |
| `Linear.params["b"]` | `b` | `(n_out,)`, broadcast over rows (7.87) |
| `Linear.backward(V)` | `W⊤v` (7.67) | Row form: `V W⊤`, shape `(n, n_in)` |
| `Linear.grads["W"]` | `v z⊤` (7.69) | Row form summed over the batch: `A⊤ V` |
| `Linear.grads["b"]` | `v` (7.70) | Row form summed over the batch: `V.sum(axis=0)` |
| `ReLU.backward(V)` | `σ′(z) ⊙ v` (7.73) | `V * (Z > 0)` |
| `SoftmaxCrossEntropy` logits `Z` | `t` in (7.75), `z[r]` in (7.76), `h̄θ(x)` | `(n, K)` |
| `SoftmaxCrossEntropy` labels `idx` | `y` | Class indices `0..K−1` |
| `SoftmaxCrossEntropy.probs_` | `φ = softmax(t)` | `(n, K)` |
| `SoftmaxCrossEntropy.backward(1.0)` | `(φ − e_y) · v` (7.75) | Divided by `n`, because the loss is a mean over the batch |
| `n` | number of examples in the batch | The notes write one example; 7.5 stacks them |

Two conventions differ from the notes and are worth stating once:

- **Rows, not columns.** The notes switch to rows in 7.5 (7.88); every
  formula above is the row form. The Linear backward functions become
  `V W⊤` and `A⊤ V`, which are (7.67) and (7.69) transposed and summed
  over the batch.
- **The loss is a mean.** `J = (1/n) Σᵢ ℓce(z⁽ⁱ⁾, y⁽ⁱ⁾)`, as every `optim`
  objective in this repo, so the loss module's backward carries a `1/n`
  that (7.75), written for one example, does not.

### Public interface

```python
class Module:
    params: dict[str, np.ndarray]    # empty for parameter-free modules
    grads: dict[str, np.ndarray]     # same keys and shapes, set by backward
    def forward(self, z: np.ndarray) -> np.ndarray: ...
    def backward(self, v: np.ndarray) -> np.ndarray: ...

class Linear(Module):
    def __init__(self, n_in: int, n_out: int, seed=None, init="he"): ...

class ReLU(Module): ...

class SoftmaxCrossEntropy:
    def forward(self, z: np.ndarray, idx: np.ndarray) -> float: ...
    def backward(self, v: float = 1.0) -> np.ndarray: ...
```

### Class and function reference

#### `Module` (class)

The common shape of every hidden-layer module: the notes' `Mᵢ` with its
parameters `θ[i]` and its backward function. It is an abstract base;
`Linear` and `ReLU` implement it. It holds two dicts, `params` (the
module's parameters by name) and `grads` (their gradients after the last
`backward`, same keys and shapes), both empty for a parameter-free
module.

- `forward(z)`: computes the module output for a batch `z` and caches
  what `backward` will need. Subclasses implement it.
- `backward(v)`: given `v = ∂J/∂output` (same shape as the last output),
  returns `∂J/∂input` (same shape as the last input) and writes
  `∂J/∂θ` into `grads`. Raises `RuntimeError` if called before
  `forward`. Subclasses implement it.
- `zero_grad()`: sets every array in `grads` to zeros of its parameter's
  shape. Not needed by `mlp.py` (each `backward` overwrites `grads`), but
  it is the usual name and the tests use it to check that overwrite.

#### `Linear(Module)` (class)

The matrix-multiplication module `MM_{W,b}(z) = W z + b` (7.38) in row
form: `forward(A) = A W + b`, with `A` `(n, n_in)`, `W` `(n_in, n_out)`,
`b` `(n_out,)` and output `(n, n_out)`.

- `__init__(n_in, n_out, seed=None, init="he")`: allocates the
  parameters. `init="he"` draws `W` from `N(0, 2 / n_in)` (He
  initialisation, which keeps the variance of ReLU activations roughly
  constant from layer to layer); `init="zeros"` sets `W = 0` (only for
  tests and the Predict step of the gate: a zero-initialised network has
  identical hidden units that stay identical). `b` starts at zero either
  way. `seed` is an int, a `np.random.Generator` or `None`. Raises
  `ValueError` for a non-positive size or an unknown `init`.
- `forward(A)`: checks `A` is `(n, n_in)`, caches it, returns `A W + b`.
- `backward(V)`: `V` is `(n, n_out)`. Sets `grads["W"] = A⊤ V` (7.69,
  summed over rows) and `grads["b"] = V.sum(axis=0)` (7.70, summed over
  rows), and returns `V W⊤` (7.67). Uses the parameters as they were at
  the last `forward`, which is what the chain rule needs.

#### `ReLU(Module)` (class)

The activation `σ(z) = max(z, 0)` applied element-wise; no parameters.

- `forward(Z)`: caches the mask `Z > 0` and returns `Z * mask`, any
  shape.
- `backward(V)`: returns `V * mask`, the notes' `σ′(z) ⊙ v` (7.73), with
  the convention `σ′(0) = 0`. The derivative at exactly 0 does not
  exist; the tests keep inputs away from 0 for the gradient check.

#### `SoftmaxCrossEntropy` (class)

The loss module `Mₖ` of (7.64): softmax of the logits followed by the
cross-entropy with the true class, averaged over the batch. It is not a
`Module` subclass because its forward takes the labels as a second
argument and returns a scalar (the notes fold `y` into `Mₖ`, footnote 6).
It holds the cache `probs_` `(n, K)` and `idx_` `(n,)` after `forward`.

- `forward(Z, idx)`: `Z` `(n, K)` logits, `idx` `(n,)` integer class
  indices in `0..K−1`. Returns the mean cross-entropy
  `(1/n) Σᵢ [logsumexp(Zᵢ) − Zᵢ,idxᵢ]`, computed with
  `core.numerics.log_softmax`, so logits of size 1000 give a finite
  loss. Caches `probs_ = softmax(Z)` and `idx_`. Raises `ValueError` on
  shape mismatch or an index out of range.
- `backward(v=1.0)`: returns `v · (probs_ − onehot(idx_)) / n`, shape
  `(n, K)`: the notes' `(φ − e_y) · v` (7.75) for each row, divided by
  `n` for the mean. Raises `RuntimeError` before `forward`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `Module._require_cache(name)` | Raises `RuntimeError("backward called before forward")` if the cache attribute is still `None` |
| `_rng(seed)` | `np.random.default_rng(seed)`, passing a `Generator` through unchanged |

### Classes and data structures

| Class | Field | Shape | Meaning |
|---|---|---|---|
| `Linear` | `params["W"]`, `grads["W"]` | `(n_in, n_out)` | Weights and their gradient |
| `Linear` | `params["b"]`, `grads["b"]` | `(n_out,)` | Bias and its gradient |
| `Linear` | `_A` | `(n, n_in)` | Input of the last `forward` |
| `ReLU` | `_mask` | input shape, bool | `Z > 0` from the last `forward` |
| `SoftmaxCrossEntropy` | `probs_` | `(n, K)` | `softmax(Z)` from the last `forward` |
| `SoftmaxCrossEntropy` | `idx_` | `(n,)` int | Labels from the last `forward` |

Invariant: after `backward`, every `grads[k]` has the shape of
`params[k]`. `mlp.py` may **replace** a `params` entry with a different
array of the same shape (a view into its flat parameter vector) between
passes; modules read `self.params[...]` on every call and never keep a
reference to a parameter array.

### Contracts

- Inputs are not modified. `forward` caches its input by reference, so a
  caller that changes the input array in place before `backward` gets
  wrong gradients; `mlp.py` never does.
- Shapes are checked in `Linear.forward` and `SoftmaxCrossEntropy.forward`
  (`ValueError`); `ReLU` accepts any shape.
- `backward` before `forward` raises `RuntimeError`.
- Float64 throughout. No loops over examples: every routine is one or two
  array operations.

### Dependencies

NumPy; `mlfs.core.numerics` (`log_softmax`, `softmax`). Used by `mlp.py`.
It imports no other model package.

## Tests

`tests/test_modules.py`. Gradient checks use `core.gradcheck.check_grad`
at tolerance `1e-7`, through the scalar `J = Σ (G ⊙ forward(z))` for a
fixed random `G`, whose gradient with respect to the output is exactly
`G`, so `backward(G)` must equal the numerical `∂J/∂input` and
`grads` the numerical `∂J/∂θ`.

1. **`Linear` gradient check** with respect to the input, `W` and `b`
   (`n = 7`, `n_in = 5`, `n_out = 3`); `forward` equals `A @ W + b`.
2. **`ReLU` gradient check** on inputs with `|z| > 0.1` (away from the
   kink); `backward` is zero exactly where the input was negative.
3. **`SoftmaxCrossEntropy` gradient check** with respect to the logits;
   the loss equals `core.metrics.log_loss` of `softmax(Z)`; `backward`
   equals `(softmax(Z) − onehot) / n` to `1e-12`; logits of size 1000
   give a finite loss and gradient.
4. **Chain.** `Linear → ReLU → Linear → SoftmaxCrossEntropy` checked end
   to end with respect to the input and all four parameters, by calling
   the backward functions in reverse order (Algorithm 3 by hand).
5. **Behaviour.** `backward` before `forward` raises `RuntimeError`;
   wrong input width, wrong label count, out-of-range labels and a bad
   `init` raise `ValueError`; `init="he"` gives `W.std()` close to
   `sqrt(2 / n_in)` for a large layer; the same seed gives the same
   weights; inputs are not modified; `backward` overwrites (does not
   accumulate) `grads`.

## Code walkthrough

### `Linear`

```python
def forward(self, A):
    self._A = A                     # u[i-1], needed for dJ/dW
    self._W = self.params["W"]      # the W this output was computed with
    return A @ self._W + self.params["b"]

def backward(self, V):
    self.grads = {"W": self._A.T @ V,   # (7.69), summed over rows
                  "b": V.sum(axis=0)}   # (7.70), summed over rows
    return V @ self._W.T                # (7.67)
```

Why the row forms are right: for one example the notes have
`∂J/∂W = v z⊤` with `W` `(n_out, n_in)`. Our `W` is the transpose, so
one example contributes `z v⊤`, an `(n_in, n_out)` outer product; with
the examples stacked as the rows of `A` and `V`, `Σᵢ zᵢ vᵢ⊤ = A⊤ V`.
The bias is added to every row, so its gradient is the sum of the rows
of `V`. The input gradient `W⊤ v` per example becomes `V W⊤` for the
stack. `backward` builds a fresh `grads` dict, so a second call
overwrites rather than accumulates.

`forward` also caches the `W` it used (`_W`), not only `A`. `mlp.py`
swaps `params["W"]` between passes (it points the module at a view of
the optimiser's current vector), and the input gradient must use the
weights that produced the output being differentiated. Caching both
makes `backward` depend only on what `forward` saw.

He initialisation draws `W ~ N(0, 2/n_in)`. Half the ReLU units are off
on average, which halves the variance of the next layer's input; the
factor 2 puts it back, so activations neither shrink nor grow with
depth. The generator can be passed in (`seed=rng`), which is how
`mlp.py` initialises all layers from one seed.

### `ReLU`

`forward` stores the boolean mask `Z > 0` and returns `Z * mask`;
`backward` returns `V * mask`. That is (7.73) with `σ′(z) = 1{z > 0}`,
which takes `σ′(0) = 0`. Storing the mask rather than `Z` is enough,
because the derivative only needs the sign.

### `SoftmaxCrossEntropy`

```python
log_p = log_softmax(Z, axis=1)              # Z - logsumexp(Z), row by row
self.probs_ = np.exp(log_p)                 # phi
return -log_p[np.arange(n), idx].mean()     # mean of -log phi_y

# backward
G = self.probs_.copy()
G[np.arange(n), self.idx_] -= 1.0           # phi - e_y   (7.75)
return G * (v / n)
```

The loss goes through `core.numerics.log_softmax`, which subtracts the
row maximum inside `logsumexp`, so a logit of 1000 never reaches
`exp`. The probabilities are `exp(log_p)` rather than a second softmax
call, so loss and gradient come from the same numbers. The one-hot
`e_y` is never built: subtracting 1 at `(i, yᵢ)` with fancy indexing
does the same. The `1/n` is the mean; (7.75) is written for one example.

Labels are checked to be integers in `0..K−1`: a float label array
would index wrongly, so it raises rather than being cast.

### Changes from the design

- `Linear` caches `_W` as well as `_A` (see above); the design only
  promised that backward uses the forward-time parameters.
- The internal helper is `Module._require_cache(name)` as designed; the
  loss module checks `probs_` directly because it is not a `Module`.
- Otherwise as designed.
