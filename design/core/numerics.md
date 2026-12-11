# `mlfs/core/numerics.py`

Status: Walkthrough done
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

The file has two halves: log-space helpers, then Cholesky solves. Every
log-space helper follows the same idea: rearrange the formula so `exp` is
only ever applied to a number at most 0, whose result lies in (0, 1] and
cannot overflow.

### `logsumexp`

```python
m = np.max(a, axis=axis, keepdims=True)
m = np.where(np.isfinite(m), m, 0.0)
out = np.log(np.sum(np.exp(a - m), axis=axis, keepdims=True)) + m
```

- The identity is `log Σ exp(aᵢ) = m + log Σ exp(aᵢ − m)` for any `m`.
  Choosing `m = max(a)` makes the largest term `exp(0) = 1`, so the sum is
  between 1 and n: no overflow, and no underflow to `log(0)` either.
- `keepdims=True` inside the computation keeps `m` broadcastable against `a`
  for any `axis`, including a tuple of axes. The caller's `keepdims` is
  applied at the end with `np.squeeze` (or `reshape(())` for a full
  reduction).
- **The all `-inf` slice.** Its max is `-inf`, and `a − m` would be
  `-inf − (-inf) = NaN`. Replacing a non-finite `m` with 0 makes the sum
  `Σ exp(-inf) = 0`, and `log(0) = -inf` is the right answer (the log of an
  empty sum). `np.errstate(divide="ignore")` silences the warning NumPy
  raises for that `log(0)`.
- `out[()]` turns a 0-d array into a NumPy scalar, which is a subclass of
  Python `float`, so a full reduction reads like a number.

### `sigmoid`

```python
e = np.exp(-np.abs(z))
return np.where(z >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
```

For `z ≥ 0` the usual `1 / (1 + e^{-z})` is safe. For `z < 0` it would need
`e^{-z} = e^{|z|}`, which overflows past `|z| ≈ 709`; multiplying top and
bottom by `e^{z}` gives `e^{z} / (1 + e^{z})`, which is safe. Both branches
only need `e^{-|z|}`, so it is computed once. `np.where` evaluates both
branches everywhere, which is fine here because neither can overflow.

### `log_sigmoid`

`log σ(z) = −log(1 + e^{−z})`, and `np.logaddexp(0, −z)` computes
`log(e⁰ + e^{−z})` stably. Taking `log(sigmoid(z))` instead fails in both
tails: at `z = −1000` the sigmoid underflows to 0 and the log is `-inf`; at
`z = 40` the sigmoid rounds to exactly 1 and the log is 0 instead of
`−e^{−40}`. This is the function behind a stable logistic loss in module 2.

### `log_softmax` and `softmax`

- `log_softmax` is one line, `z − logsumexp(z, axis, keepdims=True)`, which
  inherits all of `logsumexp`'s stability. Use it for cross-entropy: a class
  with probability `e^{-800}` gets log-probability −800, where
  `log(softmax(z))` would give `-inf`.
- `softmax` subtracts the row max before `exp`. Softmax is unchanged by
  adding a constant to all logits (the `e^{c}` cancels top and bottom), so
  the shift costs nothing and keeps the largest `exp` at 1.

### `cholesky`

Checks `A` is square, adds `jitter · I` if asked (on a copy, so `A` is not
modified), and calls `np.linalg.cholesky`, which returns the lower factor
and raises `LinAlgError` if the matrix is not positive definite. Writing the
factorisation itself was left to NumPy: the interesting algorithmic content
here is using it instead of an inverse, and LAPACK's factorisation is both
fast and numerically careful.

### `solve_triangular`: substitution

```python
for i in rows:
    solved = slice(0, i) if lower else slice(i + 1, n)
    x[i] = (x[i] - T[i, solved] @ x[solved]) / T[i, i]
```

Row `i` of a lower-triangular system reads
`T[i,0] x₀ + … + T[i,i] xᵢ = bᵢ`, and every `x` before `xᵢ` is already
known, so `xᵢ = (bᵢ − Σ_{j<i} T[i,j] xⱼ) / T[i,i]`. Upper-triangular systems
are the mirror image, solved from the last row up. `x` starts as a copy of
`b` and is overwritten in place: by the time row `i` is reached, `x[:i]`
holds solutions and `x[i:]` still holds right-hand sides. The loop is over
rows, which is inherent to substitution; the `@` is vectorised over both the
solved entries and, for a matrix `b`, every right-hand-side column. The cost
is O(n²) per right-hand side, versus O(n³) for a general solve.

NumPy has no triangular solver of its own (that lives in SciPy), which is
why this is hand-written rather than calling `np.linalg.solve` on a
triangular matrix, which would ignore the structure.

### `cho_solve` and `cholesky_solve`

`A x = b` with `A = L Lᵀ` becomes `L (Lᵀ x) = b`. Call `y = Lᵀ x`: solve
`L y = b` forward, then `Lᵀ x = y` backward. `cho_solve` takes an existing
`L`, so a model that solves against the same matrix many times (a Gaussian
process predicting at new points, say) factorises once. `cholesky_solve` is
the one-shot version.

**Why not `inv(A) @ b`?** Forming the inverse costs about three times as
much as factorising, and it is less accurate: the error of `inv(A) @ b`
scales with the condition number in a worse way than a backward-stable
factorise-and-solve. With Cholesky the factorisation also doubles as the
positive-definiteness test, which `optim.Newton` relies on.

### Changes from the design

- `optim.Newton._direction` now calls `cho_solve(L, -g)` instead of two
  `np.linalg.solve` calls on the triangular factors, as the design planned.
  Its own `np.linalg.cholesky` call is unchanged, because Newton needs to
  catch `LinAlgError` and raise the damping `mu` in a loop.
- A full reduction in `logsumexp` returns a NumPy float scalar rather than
  a 0-d array, so it can be used as a number directly.
