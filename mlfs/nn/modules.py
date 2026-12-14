"""Neural-network modules with hand-written forward and backward functions.

Each module follows notes 7.4.2: ``forward`` maps the module input u[i-1] to
its output u[i] and caches what the backward pass needs; ``backward(v)`` is the
backward function B[M_i, u[i-1]] (7.61): given v = dJ/du[i] it returns
dJ/du[i-1] and stores dJ/dtheta[i] in ``grads`` (equations B1 and B2).

Batches are rows (notes 7.5, equation 7.88): ``Linear`` computes ``A W + b``
with ``W`` of shape ``(n_in, n_out)``, the transpose of the notes' W in 7.2-7.4.

Design: ``design/nn/modules.md``.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np

from mlfs.core.numerics import log_softmax

Array = np.ndarray
Seed = Union[int, np.random.Generator, None]


def _rng(seed: Seed) -> np.random.Generator:
    if isinstance(seed, np.random.Generator):
        return seed
    return np.random.default_rng(seed)


class Module:
    """A module M_i with parameters ``params`` and their gradients ``grads``."""

    def __init__(self) -> None:
        self.params: dict[str, Array] = {}
        self.grads: dict[str, Array] = {}

    def forward(self, z: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    def backward(self, v: Array) -> Array:  # pragma: no cover - abstract
        raise NotImplementedError

    def zero_grad(self) -> None:
        """Set every gradient to zeros of its parameter's shape."""
        self.grads = {k: np.zeros_like(p) for k, p in self.params.items()}

    def _require_cache(self, name: str) -> None:
        if getattr(self, name, None) is None:
            raise RuntimeError("backward called before forward")


class Linear(Module):
    """Matrix multiplication MM_{W,b} (notes 7.38) in row form: ``A W + b``."""

    def __init__(self, n_in: int, n_out: int, seed: Seed = None, init: str = "he"):
        super().__init__()
        if int(n_in) < 1 or int(n_out) < 1:
            raise ValueError("n_in and n_out must be positive")
        self.n_in, self.n_out = int(n_in), int(n_out)
        if init == "he":
            # Var(W) = 2 / n_in keeps ReLU activations at a constant scale.
            W = _rng(seed).normal(scale=np.sqrt(2.0 / self.n_in), size=(self.n_in, self.n_out))
        elif init == "zeros":
            W = np.zeros((self.n_in, self.n_out))
        else:
            raise ValueError(f"init must be 'he' or 'zeros', got {init!r}")
        self.params = {"W": W, "b": np.zeros(self.n_out)}
        self._A: Optional[Array] = None
        self._W: Optional[Array] = None

    def forward(self, A: Array) -> Array:
        A = np.asarray(A, dtype=float)
        if A.ndim != 2 or A.shape[1] != self.n_in:
            raise ValueError(f"Linear expects shape (n, {self.n_in}), got {A.shape}")
        self._A = A
        self._W = self.params["W"]  # the W this output was computed with
        return A @ self._W + self.params["b"]

    def backward(self, V: Array) -> Array:
        self._require_cache("_A")
        V = np.asarray(V, dtype=float)
        self.grads = {
            "W": self._A.T @ V,      # (7.69) v z^T, summed over the rows
            "b": V.sum(axis=0),      # (7.70) v, summed over the rows
        }
        return V @ self._W.T         # (7.67) W^T v, row form


class ReLU(Module):
    """Element-wise ``max(z, 0)``; backward is ``sigma'(z) * v`` (7.73), sigma'(0) = 0."""

    def __init__(self) -> None:
        super().__init__()
        self._mask: Optional[Array] = None

    def forward(self, Z: Array) -> Array:
        Z = np.asarray(Z, dtype=float)
        self._mask = Z > 0
        return Z * self._mask

    def backward(self, V: Array) -> Array:
        self._require_cache("_mask")
        return np.asarray(V, dtype=float) * self._mask


class SoftmaxCrossEntropy:
    """Mean cross-entropy of ``softmax(Z)`` against class indices (the loss module M_k).

    Backward is ``(phi - e_y) * v`` per row (7.75), divided by ``n`` because the
    loss is a mean over the batch.
    """

    def __init__(self) -> None:
        self.probs_: Optional[Array] = None
        self.idx_: Optional[Array] = None

    def forward(self, Z: Array, idx: Array) -> float:
        Z = np.asarray(Z, dtype=float)
        idx = np.asarray(idx)
        if Z.ndim != 2:
            raise ValueError(f"logits must be 2-d, got shape {Z.shape}")
        n, K = Z.shape
        if idx.shape != (n,):
            raise ValueError(f"expected {n} labels, got shape {idx.shape}")
        if not np.issubdtype(idx.dtype, np.integer) or idx.min() < 0 or idx.max() >= K:
            raise ValueError(f"labels must be integers in 0..{K - 1}")
        log_p = log_softmax(Z, axis=1)
        self.probs_ = np.exp(log_p)
        self.idx_ = idx
        return float(-log_p[np.arange(n), idx].mean())

    def backward(self, v: float = 1.0) -> Array:
        if self.probs_ is None:
            raise RuntimeError("backward called before forward")
        n = self.probs_.shape[0]
        G = self.probs_.copy()
        G[np.arange(n), self.idx_] -= 1.0  # phi - e_y
        return G * (v / n)


__all__ = ["Module", "Linear", "ReLU", "SoftmaxCrossEntropy"]
