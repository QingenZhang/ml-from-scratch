"""Multi-layer perceptron classifier: modules chained forward, backward in reverse.

``MLP(x) = MM(relu(MM(... relu(MM(x)))))`` (notes 7.39) with a softmax
cross-entropy loss module on top. The backward pass is Algorithm 3 (notes
7.4.4) for any depth: start from dJ/dJ = 1 at the loss and call each module's
backward function in reverse order. Training packs every parameter into one
flat vector and hands it to ``core.optim.SGD`` (minibatch SGD with momentum).

Objective: mean cross-entropy + (alpha / 2) * sum_l ||W[l]||^2 (biases are not
penalised).

Design: ``design/nn/mlp.md``.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from mlfs.core.metrics import accuracy_score
from mlfs.core.numerics import softmax
from mlfs.core.optim import SGD, Objective
from mlfs.core.validation import check_X, encode_labels, lookup_labels
from mlfs.nn.modules import Linear, ReLU, SoftmaxCrossEntropy

Array = np.ndarray


class MLPClassifier:
    """Fully connected ReLU network with a softmax output, trained by SGD with momentum."""

    def __init__(
        self,
        hidden_sizes: tuple = (128,),
        alpha: float = 0.0,
        lr: float = 0.05,
        momentum: float = 0.9,
        batch_size: int = 64,
        n_epochs: int = 10,
        nesterov: bool = False,
        seed: Optional[int] = 0,
    ):
        self.hidden_sizes = hidden_sizes
        self.alpha = alpha
        self.lr = lr
        self.momentum = momentum
        self.batch_size = batch_size
        self.n_epochs = n_epochs
        self.nesterov = nesterov
        self.seed = seed

    # ------------------------------------------------------------ network

    def _validate(self) -> None:
        sizes = tuple(self.hidden_sizes)
        if any(int(m) != m or m < 1 for m in sizes):
            raise ValueError("hidden_sizes must be positive integers")
        if not self.alpha >= 0:
            raise ValueError("alpha must be >= 0")
        if not self.lr > 0:
            raise ValueError("lr must be > 0")
        if not 0 <= self.momentum < 1:
            raise ValueError("momentum must be in [0, 1)")
        if int(self.batch_size) != self.batch_size or self.batch_size < 1:
            raise ValueError("batch_size must be a positive integer")
        if int(self.n_epochs) != self.n_epochs or self.n_epochs < 1:
            raise ValueError("n_epochs must be a positive integer")

    def _build(self, p: int, K: int) -> None:
        """Create the modules for p inputs and K classes, and the flat-vector layout."""
        self._validate()
        rng = np.random.default_rng(self.seed)
        sizes = [p, *(int(m) for m in self.hidden_sizes), K]
        self.layers_ = []
        self._layout = []  # (name, shape, start, stop) for each parameter
        offset = 0
        for k in range(1, len(sizes)):
            if k > 1:
                self.layers_.append(ReLU())
            layer = Linear(sizes[k - 1], sizes[k], seed=rng)
            layer._index = k
            self.layers_.append(layer)
            for key in ("W", "b"):
                shape = layer.params[key].shape
                size = int(np.prod(shape))
                self._layout.append((f"{key}{k}", shape, offset, offset + size))
                offset += size
        self.loss_module_ = SoftmaxCrossEntropy()
        self._sizes = (p, K)

    def _linears(self):
        return [m for m in self.layers_ if isinstance(m, Linear)]

    def init_params(self, n_features: int, n_classes: int) -> dict[str, Array]:
        """Build the network for these sizes and return its initial parameters (copies)."""
        self._build(int(n_features), int(n_classes))
        return {f"{key}{layer._index}": layer.params[key].copy()
                for layer in self._linears() for key in ("W", "b")}

    def _set_params(self, params) -> None:
        for name, shape, _, _ in self._layout:
            if name not in params:
                raise ValueError(f"params has no entry {name!r}")
            if np.shape(params[name]) != shape:
                raise ValueError(f"params[{name!r}] must have shape {shape}, "
                                 f"got {np.shape(params[name])}")
        for layer in self._linears():
            k = layer._index
            layer.params = {"W": np.asarray(params[f"W{k}"], dtype=float),
                            "b": np.asarray(params[f"b{k}"], dtype=float)}

    def _pack(self, params) -> Array:
        return np.concatenate([np.ravel(params[name]) for name, *_ in self._layout])

    def _unpack(self, w: Array) -> dict[str, Array]:
        return {name: w[start:stop].reshape(shape) for name, shape, start, stop in self._layout}

    # ------------------------------------------------- forward and backward

    def _forward(self, X: Array) -> Array:
        out = X
        for module in self.layers_:
            out = module.forward(out)
        return out

    def _backward(self, v: Array) -> dict[str, Array]:
        for module in reversed(self.layers_):
            v = module.backward(v)
        return {f"{key}{layer._index}": layer.grads[key]
                for layer in self._linears() for key in ("W", "b")}

    def loss_and_grad(self, params, X, idx) -> tuple[float, dict[str, Array]]:
        """Objective and gradient of every parameter at ``params``, by backprop."""
        if not hasattr(self, "_layout"):
            raise RuntimeError("call init_params or fit first to build the network")
        self._set_params(params)
        logits = self._forward(np.asarray(X, dtype=float))
        J = self.loss_module_.forward(logits, np.asarray(idx))
        grads = self._backward(self.loss_module_.backward(1.0))
        if self.alpha > 0:
            for layer in self._linears():
                W = layer.params["W"]
                J += 0.5 * self.alpha * float(np.sum(W * W))
                grads[f"W{layer._index}"] = grads[f"W{layer._index}"] + self.alpha * W
        return J, grads

    # --------------------------------------------------------------- fitting

    def fit(self, X, y) -> "MLPClassifier":
        X = check_X(X)
        classes, idx = encode_labels(y)
        if idx.shape[0] != X.shape[0]:
            raise ValueError(f"X has {X.shape[0]} rows but y has {idx.shape[0]}")
        if len(classes) < 2:
            raise ValueError("y must contain at least two classes")
        w0 = self._pack(self.init_params(X.shape[1], len(classes)))

        def rows(sel):
            return (X, idx) if sel is None else (X[sel], idx[sel])

        def loss(w, sel=None):
            return self.loss_and_grad(self._unpack(w), *rows(sel))[0]

        def grad(w, sel=None):
            return self._pack(self.loss_and_grad(self._unpack(w), *rows(sel))[1])

        optimiser = SGD(lr=self.lr, momentum=self.momentum, batch_size=int(self.batch_size),
                        n_epochs=int(self.n_epochs), nesterov=self.nesterov, seed=self.seed)
        result = optimiser.minimize(Objective(loss, grad, n_samples=X.shape[0]), w0)

        self.params_ = {k: v.copy() for k, v in self._unpack(result.x).items()}
        self._set_params(self.params_)
        self.classes_ = classes
        self.n_features_in_ = X.shape[1]
        self.loss_curve_ = result.loss_history
        self.n_iter_ = result.n_iter
        return self

    # ------------------------------------------------------------ prediction

    def _check_fitted(self) -> None:
        if not hasattr(self, "params_"):
            raise RuntimeError("this MLPClassifier is not fitted yet; call fit first")

    def decision_function(self, X) -> Array:
        """Logits z[r] of shape (n, K)."""
        self._check_fitted()
        X = check_X(X, n_features=self.n_features_in_)
        self._set_params(self.params_)
        return self._forward(X)

    def predict_proba(self, X) -> Array:
        return softmax(self.decision_function(X), axis=1)

    def predict(self, X) -> Array:
        scores = self.decision_function(X)  # raises RuntimeError if not fitted
        return self.classes_[np.argmax(scores, axis=1)]

    def score(self, X, y) -> float:
        self._check_fitted()
        idx = lookup_labels(self.classes_, y)
        pred = np.argmax(self.decision_function(X), axis=1)
        return accuracy_score(idx, pred)
