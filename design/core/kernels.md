# `mlfs/core/kernels.py`

Status: Design
Module: 0, shared utilities
Used by: module 4 (kernel ridge, kernel SVM by SMO), module 8 (kernel PCA),
the Gaussian-process stretch item; `squared_distances` also suits k-means
(module 7)

## Purpose

Gram matrices `K[i, j] = k(x_i, y_j)` for the linear, polynomial and RBF
kernels, computed in a vectorised way, plus a small factory so a model can
take `kernel="rbf", gamma=0.5` and get back a callable.

Out of scope: other kernels (Laplacian, sigmoid, string kernels), kernel
approximations (Nyström, random features), and caching.

## Structures

### Public interface

```python
def squared_distances(X, Y=None) -> np.ndarray          # (n, m)
def linear_kernel(X, Y=None) -> np.ndarray
def polynomial_kernel(X, Y=None, degree=3, gamma=None, coef0=1.0) -> np.ndarray
def rbf_kernel(X, Y=None, gamma=None) -> np.ndarray
def make_kernel(kernel="rbf", **params) -> Callable[[X, Y], np.ndarray]
```

The kernels, with `d` features:

| Kernel | Formula | Default |
|---|---|---|
| linear | `x · y` | |
| polynomial | `(gamma x · y + coef0) ** degree` | `gamma = 1/d` |
| RBF | `exp(-gamma ‖x − y‖²)` | `gamma = 1/d` |

These are scikit-learn's parameterisations and defaults, so results can be
compared with `sklearn.metrics.pairwise` directly.

### Classes and data structures

None. `make_kernel` returns a closure `k(X, Y=None)`.

### Contracts

- `X` is `(n, d)` and `Y` is `(m, d)`; the result is `(n, m)`. `Y=None`
  means `Y = X`, and then the result is exactly symmetric. 1-d inputs and
  mismatched feature counts raise `ValueError`.
- `squared_distances` uses `‖x‖² + ‖y‖² − 2 x·y` (one matrix product instead
  of an `(n, m, d)` array), clips the small negative values round-off can
  produce to 0, and sets the diagonal to exactly 0 when `Y is None`. So the
  RBF Gram matrix has an exact unit diagonal.
- `gamma` must be positive and `degree` a positive integer, otherwise
  `ValueError`.
- `make_kernel` accepts `"linear"`, `"poly"` (or `"polynomial"`), `"rbf"`,
  or a callable, which is returned with `params` bound. An unknown name
  raises `ValueError`. Unknown parameters raise `TypeError` when the kernel
  is called, as Python does.

### Dependencies

NumPy only.

## Tests

`tests/test_kernels.py`: each kernel matches `sklearn.metrics.pairwise` to
1e-10 with default and explicit parameters, with and without `Y`;
`squared_distances` matches a brute-force loop and is never negative; Gram
matrices are symmetric and positive semi-definite (smallest eigenvalue above
`-1e-10` times the largest); the RBF diagonal is exactly 1; `make_kernel`
returns kernels equal to the direct calls and accepts a callable; and bad
shapes, names and parameters raise.

## Code walkthrough

*Added after implementation.*
