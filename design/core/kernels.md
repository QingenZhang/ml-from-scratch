# `mlfs/core/kernels.py`

Status: Walkthrough done
Module: 0, shared utilities
Used by: module 4 (kernel ridge, kernel SVM by SMO), module 9 (kernel PCA,
optional), the Gaussian-process stretch item; `squared_distances` also suits
k-means (module 8)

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

### Class and function reference

The file has no classes.

#### `squared_distances(X, Y=None)`

All pairwise squared Euclidean distances `‖xᵢ − yⱼ‖²`, computed with one
matrix product. The building block of the RBF kernel; also suits k-means.

- **Arguments:** `X`, `(n, d)`; `Y`, `(m, d)`, or `None` for `Y = X`.
- **Returns:** `(n, m)`, never negative. When `Y` is `None`: exactly
  symmetric with an exactly zero diagonal.
- **Raises:** `ValueError` for non-2-d inputs or different feature counts.

#### `linear_kernel(X, Y=None)`

The plain dot product `k(x, y) = x·y`. Gives back the linear model inside
any kernel method.

- **Arguments:** as for `squared_distances`.
- **Returns:** the `(n, m)` Gram matrix `X @ Y.T`.
- **Raises:** as `squared_distances`.

#### `polynomial_kernel(X, Y=None, degree=3, gamma=None, coef0=1.0)`

`k(x, y) = (γ x·y + c)^p`: an inner product over all products of up to
`degree` features (with `coef0 > 0`), without building them.

- **Arguments:** `X`, `Y` as above; `degree`, a positive integer;
  `gamma`, positive, defaulting to `1/d`; `coef0`, the constant `c`.
- **Returns:** the `(n, m)` Gram matrix.
- **Raises:** `ValueError` for a bad `degree` or `gamma`, or bad shapes.

#### `rbf_kernel(X, Y=None, gamma=None)`

The Gaussian kernel `k(x, y) = exp(−γ ‖x − y‖²)`: 1 for identical points,
decaying with distance. Large `gamma` is local, small is smooth.

- **Arguments:** `X`, `Y` as above; `gamma`, positive, defaulting to `1/d`.
- **Returns:** the `(n, m)` Gram matrix, entries in (0, 1]; an exact unit
  diagonal when `Y` is `None`.
- **Raises:** `ValueError` for a bad `gamma` or bad shapes.

#### `make_kernel(kernel="rbf", **params)`

Turns a kernel name (or your own kernel function) plus its parameters into
one function `k(X, Y=None)`, so a model can store a single kernel object.

- **Arguments:** `kernel`, `"linear"`, `"poly"`, `"polynomial"`, `"rbf"`,
  or a callable `f(X, Y, **params)`; `params`, keyword arguments for it,
  such as `gamma=0.5`.
- **Returns:** a function `k(X, Y=None)`, with a `params` attribute holding
  the bound parameters and the kernel's `__name__`.
- **Raises:** `ValueError` for an unknown name. An unknown parameter raises
  `TypeError` when `k` is first called.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_check_XY(X, Y)` | Converts to float arrays, substitutes `Y = X` when `Y` is `None`, and raises `ValueError` for non-2-d inputs or different feature counts |
| `_gamma(gamma, X)` | Returns `gamma`, or `1/d` if it is `None`; raises `ValueError` if it is not positive |
| `_KERNELS` | Dict from kernel name to function, used by `make_kernel` |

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

### `_check_XY` and `_gamma`

`_check_XY` converts to float arrays, substitutes `Y = X` when `Y` is
`None`, and raises `ValueError` for non-2-d inputs or mismatched feature
counts. Requiring 2-d is deliberate: a single sample must be passed as
`(1, d)`, so there is never doubt whether a 1-d array is one sample or one
feature. `_gamma` applies the `1/d` default (scikit-learn's), which keeps
`gamma · x·y` or `gamma · ‖x − y‖²` roughly O(1) for standardised features
whatever the dimension, and rejects non-positive values.

### `squared_distances`: the expansion trick

```python
x_sq = np.sum(X**2, axis=1)[:, None]     # (n, 1)
y_sq = np.sum(Y**2, axis=1)[None, :]     # (1, m)
D = x_sq + y_sq - 2.0 * (X @ Y.T)        # (n, m) by broadcasting
```

- `‖x − y‖² = ‖x‖² + ‖y‖² − 2 x·y`. The cross term for all pairs is one
  matrix product `X @ Y.T`, and the two norm vectors broadcast into an
  `(n, m)` grid. The direct route, `X[:, None, :] − Y[None, :, :]`, builds
  an `(n, m, d)` array: d times the memory, and much slower.
- **Cancellation.** For two nearby points far from the origin the formula
  subtracts large, nearly equal numbers, and the result can come out
  slightly negative. `np.maximum(D, 0.0, out=D)` clips those in place. A
  negative squared distance would make an RBF entry exceed 1 and break
  positive semi-definiteness.
- **Self-distances.** When `Y is None`, the diagonal is set to exactly 0
  (round-off can leave values like 1e-12), and `D` is replaced by
  `(D + Dᵀ)/2`. `X @ X.T` is symmetric in exact arithmetic but can differ
  in the last bit across the diagonal, and an asymmetric Gram matrix upsets
  later Cholesky and eigenvalue routines. The test uses data offset by 1e4
  to provoke exactly this.
- `y_sq = x_sq.T` reuses the row norms in the self case.

### `linear_kernel` and `polynomial_kernel`

`linear_kernel` is `X @ Y.T`. `polynomial_kernel` is
`(gamma · X @ Y.T + coef0) ** degree`, elementwise. With `coef0 > 0` it
contains every monomial of the features up to `degree`; with `coef0 = 0`
only those of exactly `degree`. `degree` is checked to be a positive
integer and then cast with `int()` so `2.0` behaves like `2`.

### `rbf_kernel`

`np.exp(−gamma · squared_distances(X, Y))`. Because the distances are
clipped at 0 and the self-diagonal is exactly 0, every entry is in (0, 1]
and the self Gram matrix has an exact unit diagonal (`exp(0) = 1`).
Large `gamma` makes the kernel local (each point only sees close
neighbours); small `gamma` makes it nearly constant. `X` is validated
before `gamma` is computed so the default `1/d` uses the right `d`.

### `make_kernel`

Looks the name up in `_KERNELS` (or takes a callable as-is) and returns a
closure `k(X, Y=None)` that calls it with `params` bound, so module 4's
models can store one kernel object and call `self.kernel(X_train, X_new)`
without carrying the parameters around. Parameters are not validated
against the kernel's signature up front; an unknown one surfaces as
Python's own `TypeError` on the first call. The closure carries
`__name__` and a `params` dict so a model's `repr` or an experiment's
legend can say which kernel it used.

### Changes from the design

- `squared_distances` also symmetrises the self case, `(D + Dᵀ)/2`, to make
  "exactly symmetric" hold under round-off; the design only promised the
  zero diagonal and the clipping.
- The closure from `make_kernel` has a `params` attribute, for display.
