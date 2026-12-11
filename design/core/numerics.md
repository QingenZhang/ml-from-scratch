# `mlfs/core/numerics.py`

Status: Design
Module: 0, shared utilities
Used by: modules 2 (GLMs: sigmoid, softmax, log-sum-exp in the losses),
3 (generative classifiers: log-space posteriors), 4 (kernel ridge: Cholesky
solve), 7 (GMM: log-sum-exp responsibilities), 9 (MLP: softmax
cross-entropy), and `optim.Newton`

## Purpose

The textbook formulas for these quantities overflow, underflow or lose digits
in float64. `exp(1000)` is `inf`, `1 / (1 + exp(800))` is fine but
`1 / (1 + exp(-(-800)))` warns and rounds, `log(sum(exp(a)))` is `inf` for
`a = [1000, 1000]`, and `inv(A) @ b` is slower and less accurate than a
factorise-and-solve. This file holds one stable version of each, so every
module uses the same tested code instead of rewriting it inline.

Out of scope: general dense linear algebra (LU, QR, SVD stay as
`np.linalg` calls inside the modules that compare them), sparse matrices,
and anything not shared by at least two modules.

## Structures

### Public interface

```python
def logsumexp(a, axis=None, keepdims=False) -> np.ndarray | float
def sigmoid(z) -> np.ndarray
def log_sigmoid(z) -> np.ndarray
def softmax(z, axis=-1) -> np.ndarray
def log_softmax(z, axis=-1) -> np.ndarray

def cholesky(A, jitter=0.0) -> np.ndarray              # lower factor L
def solve_triangular(T, b, lower=True) -> np.ndarray
def cho_solve(L, b) -> np.ndarray                       # solve A x = b given L
def cholesky_solve(A, b, jitter=0.0) -> np.ndarray      # factor, then solve
```

### Classes and data structures

None: plain functions on arrays.

### Contracts

- **Shapes.** The elementwise functions (`sigmoid`, `log_sigmoid`) return
  the shape of `z`, and a Python float in gives a 0-d array out.
  `softmax` and `log_softmax` return the shape of `z` and normalise along
  `axis`. `logsumexp` follows `np.sum`'s `axis` and `keepdims` rules.
- **Infinities.** `logsumexp` of all `-inf` is `-inf` (the log of an empty
  sum), not NaN. `sigmoid(+inf) = 1`, `sigmoid(-inf) = 0`.
- **Linear solves.** `A` must be square and symmetric positive definite;
  `b` may be a vector `(n,)` or a matrix `(n, k)` of right-hand sides, and
  the result has the shape of `b`. `cholesky` raises
  `np.linalg.LinAlgError` if `A + jitter * I` is not positive definite, and
  `ValueError` if `A` is not square. Symmetry is not checked (NumPy reads the
  lower triangle only).
- **No explicit inverses.** Nothing in this file forms `inv(A)`.
- Inputs are never modified.

### Dependencies

NumPy only. Used by `optim.Newton`, which currently calls
`np.linalg.cholesky` and `np.linalg.solve` itself, and will switch to
`cho_solve`.

## Tests

`tests/test_numerics.py`:

- `logsumexp` matches `log(sum(exp(a)))` on moderate inputs, is finite on
  `[1000, 1000]` (answer `1000 + log 2`), handles `axis` and `keepdims`,
  returns `-inf` for all `-inf`, and matches `scipy.special.logsumexp`.
- `sigmoid` matches `1 / (1 + exp(-z))` on moderate inputs, raises no
  overflow warning at `±1000`, satisfies `sigmoid(-z) = 1 - sigmoid(z)`, and
  its derivative `s(1 - s)` passes `check_grad`.
- `log_sigmoid` is finite at `-1000` (answer `-1000`) and equals
  `log(sigmoid(z))` where the latter is accurate.
- `softmax` rows sum to 1, are unchanged by adding a constant to a row, are
  finite at logits of 1000, and `exp(log_softmax) == softmax`.
- `cholesky_solve` matches `np.linalg.solve` on a random SPD matrix for a
  vector and a matrix right-hand side; `solve_triangular` matches
  `np.linalg.solve` for lower and upper triangular systems; `cholesky`
  raises on an indefinite matrix and succeeds once `jitter` is large enough.

## Code walkthrough

*Added after implementation.*
