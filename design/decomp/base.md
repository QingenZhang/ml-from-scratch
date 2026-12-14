# `mlfs/decomp/base.py`

Status: Walkthrough done
Module: 9, PCA and ICA
Derivation: `notes/decomp.md` (notes ch. 12: normalising the data and the
empirical covariance `Σ`; ch. 13: zero-mean data for ICA)

## Purpose

The linear algebra that both models in the `decomp` package need, so that
`pca.py` and `ica.py` share it without importing each other (the same
pattern as `mixture/base.py`):

- **Normalising the data** (ch. 12, before PCA): subtract each feature's
  mean `μⱼ` and, optionally, divide by its standard deviation `σⱼ`. ICA
  needs the centring too (ch. 13 footnote: the sigmoid density has mean 0,
  so the data must as well).
- **The empirical covariance** `Σ = (1/n) Σᵢ x⁽ⁱ⁾x⁽ⁱ⁾ᵀ` of centred data
  (ch. 12, a maximum-likelihood estimate divided by `n`, as everywhere in
  this repo).
- **The top `k` eigenvectors of `Σ`**, sorted by eigenvalue, with a fixed
  sign rule so results are reproducible (an eigenvector's sign is
  arbitrary: `u` and `−u` span the same line).
- **A whitening matrix** `K` with `(1/n) Σᵢ (Kx⁽ⁱ⁾)(Kx⁽ⁱ⁾)ᵀ = I`, which
  PCA uses for `whiten=True` and ICA uses as preprocessing.

Callers: `pca.py`, `ica.py`, the Module 9 experiment, the tests.

Out of scope: weighted or incremental covariance estimates, randomised
eigen-solvers, rank-deficient whitening (it raises instead).

## Structures

### Notation

| Code | Notes (ch. 12, 13) | Meaning |
|---|---|---|
| `p` (features) | `d` | |
| `mean` | `μ = (μ₁..μ_d)` | Feature means |
| `std` | `σ = (σ₁..σ_d)` | Feature standard deviations (divided by `n`) |
| `covariance(Xc)` | `Σ = (1/n) Σᵢ x⁽ⁱ⁾x⁽ⁱ⁾ᵀ` | Of centred data |
| `top_eigh(S, k)` | `u₁..u_k` and their eigenvalues `λ₁ ≥ … ≥ λ_k` | Rows of the returned matrix are the `uⱼ` |
| `whitening_matrix(Xc)` | not in the notes | `K = Λ^{-1/2} Uᵀ` |

### Public interface

```python
def standardize(X, scale=False) -> tuple[np.ndarray, np.ndarray]   # mean (p,), std (p,)
def covariance(Xc) -> np.ndarray                                    # (p, p)
def flip_signs(V) -> np.ndarray                                     # (k, p)
def top_eigh(S, k=None) -> tuple[np.ndarray, np.ndarray]            # values (k,), vectors (k, p)
def whitening_matrix(Xc, rtol=1e-10) -> np.ndarray                  # (p, p)
```

### Class and function reference

#### `standardize(X, scale=False)`

The notes' preprocessing step for PCA: the per-feature mean and, with
`scale=True`, the per-feature standard deviation that the data are
divided by. It returns the statistics rather than the transformed data,
because the models keep them to transform new data the same way.

- **Arguments:** `X` `(n, p)` float; `scale` whether to compute `σ`.
- **Returns:** `mean` `(p,)` and `std` `(p,)`. With `scale=False`, `std`
  is all ones. A feature with `σⱼ = 0` (constant) gets `std = 1`, so
  dividing by it leaves that feature at 0 rather than producing NaN (as
  scikit-learn's `StandardScaler`).

#### `covariance(Xc)`

The empirical covariance `(1/n) XcᵀXc` of already-centred data, made
exactly symmetric (`(S + Sᵀ)/2`) so `eigh` sees a symmetric matrix.

- **Arguments:** `Xc` `(n, p)`, centred.
- **Returns:** `(p, p)` float.

#### `flip_signs(V)`

The sign rule for eigenvectors and principal components: each row is
multiplied by ±1 so that its entry of largest absolute value is positive
(the first such entry on a tie). It is scikit-learn's rule for `PCA`
(`svd_flip` with `u_based_decision=False`), so components can be compared
with scikit-learn's without sign juggling.

- **Arguments:** `V` `(k, p)`.
- **Returns:** a new `(k, p)` array; `V` is not modified.

#### `top_eigh(S, k=None)`

The top `k` eigenpairs of a symmetric matrix, largest eigenvalue first:
the notes' "top `k` eigenvectors of `Σ`".

- **Arguments:** `S` `(p, p)` symmetric; `k` an int in `1..p`, or `None`
  for all `p`.
- **Returns:** `values` `(k,)` in decreasing order, and `vectors`
  `(k, p)` whose row `j` is the unit eigenvector for `values[j]`, signs
  set by `flip_signs`. Tiny negative eigenvalues from round-off (a
  covariance is positive semi-definite) are clipped to 0.
- **Raises:** `ValueError` if `S` is not square or `k` is out of range.

#### `whitening_matrix(Xc, rtol=1e-10)`

The PCA whitening matrix `K = Λ^{-1/2} Uᵀ`, where `Σ = UΛUᵀ` is the
covariance of `Xc`. Then `z = Kx` has covariance `I`: the data are
rotated onto the principal axes and each axis is scaled to unit
variance. ICA starts from whitened data because then the unmixing
matrix it still has to find is (at the optimum) a rotation, which is a
much easier problem for gradient ascent.

- **Arguments:** `Xc` `(n, p)` centred; `rtol` the smallest eigenvalue
  allowed, relative to the largest.
- **Returns:** `K` `(p, p)`, rows in decreasing order of variance (row
  `j` is `uⱼᵀ / √λⱼ`).
- **Raises:** `ValueError` if `Σ` is singular to `rtol` (fewer samples
  than features, or linearly dependent features): such data cannot be
  whitened to `p` dimensions.

#### Internal helpers

None.

### Classes and data structures

No classes; every function is pure and returns new arrays.

### Contracts

- Covariances are divided by `n` (the notes' and this repo's
  convention), not `n − 1` as in scikit-learn's `PCA.explained_variance_`.
- Inputs are never modified.
- Eigenvectors are always unit length and sign-fixed by `flip_signs`.

### Dependencies

NumPy only. Used by `mlfs.decomp.pca` and `mlfs.decomp.ica`; imports no
model file.

## Tests

`tests/test_decomp_base.py` (`base.py` exists in other packages, so the
package prefix is needed).

1. `standardize`: the mean and the `n`-divided standard deviation match
   NumPy's; `scale=False` gives ones; a constant feature gets `std = 1`;
   input not modified.
2. `covariance` equals `np.cov(Xc, rowvar=False, bias=True)` and is
   exactly symmetric.
3. `top_eigh`: `S uⱼ = λⱼ uⱼ` to `1e-10`; values decreasing; vectors
   orthonormal; `k` truncates; bad `k` raises.
4. `flip_signs`: largest-magnitude entry of each row positive; idempotent;
   applying it to `−V` gives the same result as to `V`.
5. `whitening_matrix`: `covariance(Xc Kᵀ)` is `I` to `1e-10`;
   rank-deficient data (`n < p`, or a duplicated column) raises.

## Code walkthrough

Every function is a few lines of NumPy; the points worth knowing are the
numerical choices.

### `standardize(X, scale)`

```python
mean = X.mean(axis=0)
std = X.std(axis=0)          # ddof = 0: divided by n, the notes' σⱼ
std[std == 0.0] = 1.0        # constant feature: (x − μ)/1 = 0, not 0/0
```

It returns statistics, not data, so `PCA` and `ICA` can store them and
apply the same normalisation in `transform`.

### `covariance(Xc)`

`Xc.T @ Xc / n`, then `(S + S.T) / 2`. The product is symmetric in exact
arithmetic but can differ in the last bit between `S[i, j]` and
`S[j, i]`; averaging makes it exactly symmetric, which `eigh` assumes (it
reads only one triangle).

### `flip_signs(V)`

```python
big = argmax(|V|, axis=1)                 # first maximum on a tie
signs = sign(V[rows, big]); signs[signs == 0] = 1
return V * signs[:, None]
```

The same rule as scikit-learn's `svd_flip(..., u_based_decision=False)`,
which is what makes `PCA.components_` comparable entry by entry. `V` is
copied first (`np.array`), so the caller's array is untouched.

### `top_eigh(S, k)`

`np.linalg.eigh` returns eigenvalues in ascending order with eigenvectors
as columns; the code reorders them descending, keeps `k`, transposes so
each eigenvector is a row (the layout of `components_`), and fixes the
signs. A covariance is positive semi-definite, but round-off can make a
zero eigenvalue come out as `−1e-17`; `np.maximum(values, 0)` clips it, so
`√λ` and ratios never see a negative.

### `whitening_matrix(Xc, rtol)`

```python
values, vectors = top_eigh(covariance(Xc))   # Σ = U Λ Uᵀ, rows of `vectors` are uⱼᵀ
if values[-1] <= rtol * values[0]: raise
return vectors / sqrt(values)[:, None]        # K = Λ^{-1/2} Uᵀ
```

Then `covariance(Xc Kᵀ) = K Σ Kᵀ = Λ^{-1/2} Uᵀ U Λ Uᵀ U Λ^{-1/2} = I`. The
check is relative to the largest eigenvalue so it does not depend on the
units of the data.

### What the tests show

`tests/test_decomp_base.py`: the statistics match NumPy's, the covariance
equals `np.cov(..., bias=True)` and is exactly symmetric, eigenpairs
satisfy `S u = λ u` to `1e-10` with orthonormal rows, the sign rule is
idempotent and ignores the input's sign, whitened data have covariance
`I` to `1e-10`, and `n < p` or a duplicated column raises.

### Changes from the design

None.
