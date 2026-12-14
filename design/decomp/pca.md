# `mlfs/decomp/pca.py`

Status: Walkthrough done
Module: 9, PCA and ICA
Derivation: `notes/decomp.md` (notes ch. 12: PCA as the unit vector `u`
maximising the variance of the projections, `uᵀΣu`, which is the
principal eigenvector of `Σ`)

## Purpose

The notes' principal components analysis (ch. 12). Given
`x⁽¹⁾, …, x⁽ⁿ⁾ ∈ ℝᵈ`:

1. **Normalise:** subtract each feature's mean `μⱼ`, and optionally divide
   by its standard deviation `σⱼ` (the notes do both; the scaling "may be
   omitted" when features share a scale, so it is the `scale` option, off
   by default as in scikit-learn).
2. **Find the directions:** the top `k` eigenvectors `u₁, …, u_k` of
   `Σ = (1/n) Σᵢ x⁽ⁱ⁾x⁽ⁱ⁾ᵀ`. The notes derive this for `k = 1` from
   maximising `uᵀΣu` subject to `‖u‖ = 1` (a Lagrange multiplier gives
   `Σu = λu`, and the variance of the projections is then `λ`); the top
   `k` eigenvectors maximise `Σᵢ ‖y⁽ⁱ⁾‖²` over all orthonormal bases of
   size `k`.
3. **Represent:** `y⁽ⁱ⁾ = (u₁ᵀx⁽ⁱ⁾, …, u_kᵀx⁽ⁱ⁾) ∈ ℝᵏ`.

The notes also mention the second derivation, PCA as the subspace that
minimises the error of projecting the data onto it. That view is what
`inverse_transform` and `reconstruction_error` expose: the mean squared
reconstruction error on the training data equals the sum of the
discarded eigenvalues `λ_{k+1} + … + λ_d`, a test checks it.

Two solvers give the same answer:

- `solver="eig"`: the notes' recipe literally, `eigh` of the `d × d`
  covariance (`base.covariance`, `base.top_eigh`). Cost `O(nd² + d³)`.
- `solver="svd"` (default): the SVD of the centred data matrix,
  `Xc = U S Vᵀ`. Since `Σ = (1/n) XcᵀXc = V (S²/n) Vᵀ`, the rows of `Vᵀ`
  are the eigenvectors of `Σ` and `λⱼ = sⱼ²/n`. It never forms `XcᵀXc`,
  which squares the condition number, so it keeps small eigenvalues
  accurate; it is what scikit-learn uses.

Callers: the tests, the Module 9 experiment, users.

Out of scope: incremental and randomised PCA, probabilistic PCA (the
optional `ppca.py`), kernel PCA (the optional `kernel_pca.py`), a
likelihood `score`, and choosing `k` by MLE (scikit-learn's `"mle"`).

## Structures

### Notation

| Code | Notes (ch. 12) | Meaning |
|---|---|---|
| `p` (features) | `d` | |
| `n_components`, `n_components_` | `k` | Number of components kept |
| `mean_` | `μ` | Feature means |
| `scale_` | `σ` | Feature standard deviations with `scale=True`, else ones |
| `components_` | `u₁, …, u_k` | `(k, p)`, row `j` is `u_{j+1}`, orthonormal |
| `explained_variance_` | `λ₁ ≥ … ≥ λ_k` | Eigenvalues of `Σ`: the variance of the data along each `uⱼ` (divided by `n`) |
| `explained_variance_ratio_` | `λⱼ / Σₗ λₗ` | Fraction of the total variance along each `uⱼ` |
| `transform(X)` | `y⁽ⁱ⁾ = (u₁ᵀx⁽ⁱ⁾, …, u_kᵀx⁽ⁱ⁾)` | On normalised `x` |

### Public interface

```python
class PCA:
    def __init__(self, n_components=None, scale=False, whiten=False, solver="svd"): ...
    def fit(self, X) -> "PCA": ...
    def transform(self, X) -> np.ndarray: ...               # (m, k)
    def fit_transform(self, X) -> np.ndarray: ...           # (n, k)
    def inverse_transform(self, Y) -> np.ndarray: ...       # (m, p)
    def reconstruction_error(self, X) -> float: ...
```

### Class and function reference

#### `PCA` (class)

Principal components analysis: finds the `k` orthonormal directions of
largest variance in the data and represents each example by its
coordinates along them. Use it to compress, to visualise in 2 or 3
dimensions, to preprocess before a supervised model, or to denoise (the
notes' four applications).

- `__init__(n_components=None, scale=False, whiten=False, solver="svd")`:
  - `n_components`: `None` keeps all `min(n, p)` components; an int `k`
    in `1..min(n, p)` keeps `k`; a float in `(0, 1)` keeps the smallest
    `k` whose cumulative explained-variance ratio exceeds it (as
    scikit-learn).
  - `scale`: also divide each feature by its standard deviation (the
    notes' full normalisation); `False` only centres.
  - `whiten`: `transform` also divides each coordinate by `√λⱼ`, so the
    outputs have unit variance (covariance exactly `I` on the training
    data, since `λ` is divided by `n`).
  - `solver`: `"svd"` or `"eig"`, see Purpose.
  - Raises `ValueError` for an unknown solver, an int below 1, or a
    float outside `(0, 1)`.
- `fit(X)`: checks `X` (`core.validation.check_X`), normalises it
  (`base.standardize`), finds the eigenpairs by the chosen solver, sets
  their signs with `base.flip_signs`, picks `k` and stores the fields in
  the table below. Raises `ValueError` if an int `n_components` exceeds
  `min(n, p)`, or if `whiten=True` and a kept `λⱼ` is zero (relative to
  `λ₁`), since that coordinate cannot be scaled to unit variance.
  Returns `self`.
- `transform(X)`: `Y = ((X − μ)/σ) Ukᵀ`, divided column-wise by `√λ`
  when whitening. `(m, k)`.
- `fit_transform(X)`: `fit(X).transform(X)`.
- `inverse_transform(Y)`: maps coordinates back to the original feature
  space, `X̂ = (Y Uk) σ + μ` (multiplying by `√λ` first when whitening).
  This is the projection of `x` onto the `k`-dimensional subspace
  through `μ`. `(m, p)`.
- `reconstruction_error(X)`: the mean over rows of `‖x − x̂‖²` with
  `x̂ = inverse_transform(transform(x))`, in the original units. On the
  training data with `scale=False` it equals `λ_{k+1} + … + λ_d`, the
  variance PCA throws away.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_eigen_svd(Z)` | Eigenvalues `s²/n` and sign-fixed eigenvectors from the thin SVD of the normalised data `Z` |
| `_eigen_eig(Z)` | The same from `base.top_eigh(base.covariance(Z))` |
| `_choose_k(ratio, n_components, max_k)` | Resolves `n_components` (None, int or float) to an int `k` |
| `PCA._check_fitted()` | `RuntimeError` before `fit` |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `mean_` | `(p,)` float | `μ` |
| `scale_` | `(p,)` float | `σ`, or ones when `scale=False` |
| `components_` | `(k, p)` float | `u₁..u_k`, orthonormal rows, largest entry of each row positive |
| `explained_variance_` | `(k,)` float | `λ₁ ≥ … ≥ λ_k`, divided by `n` |
| `explained_variance_ratio_` | `(k,)` float | `λⱼ / total_variance_` |
| `singular_values_` | `(k,)` float | `sⱼ = √(nλⱼ)`, the singular values of the normalised data |
| `total_variance_` | float | `Σ` of all `min(n, p)` eigenvalues, i.e. `tr Σ` |
| `n_components_` | int | `k` |
| `n_features_in_`, `n_samples_` | int | `p`, `n` |

### Contracts

- **Variances are divided by `n`** (the notes' `Σ`), so
  `explained_variance_` is scikit-learn's times `(n − 1)/n`;
  `explained_variance_ratio_`, `components_` and (without whitening)
  `transform` match scikit-learn's exactly. With whitening our outputs
  are scikit-learn's times `√(n/(n−1))`: ours have covariance `I` with
  the `n`-divided estimate.
- `components_` match scikit-learn's `PCA` signs (both use the rule in
  `base.flip_signs`), except when a row has two entries of equal largest
  magnitude.
- `X` is copied and never modified.

### Dependencies

NumPy; `mlfs.decomp.base` (`standardize`, `covariance`, `top_eigh`,
`flip_signs`); `mlfs.core.validation` (`check_X`). Imports no other model
file.

## Tests

`tests/test_pca.py`, on correlated Gaussian data (`n = 300`, `p = 6`,
covariance with eigenvalues from 10 down to 0.01), on a wide set
(`n = 20`, `p = 50`) and on data with features on very different scales.

1. **Agreement with scikit-learn.** `components_` (same signs),
   `explained_variance_ratio_` and `transform` match
   `sklearn.decomposition.PCA` (full SVD solver) to `1e-8`;
   `explained_variance_` equals scikit-learn's times `(n − 1)/n`;
   `inverse_transform` matches; a float `n_components` picks the same
   `k`; `scale=True` matches `StandardScaler` then `PCA`; whitened outputs
   are scikit-learn's times `√(n/(n−1))`.
2. **The notes' derivation.**
   - `components_` are orthonormal and `Σ uⱼ = λⱼ uⱼ`.
   - The variance of the projections onto `u₁`, `(1/n) Σᵢ (u₁ᵀx⁽ⁱ⁾)²`,
     equals `λ₁` and is at least that onto 1000 random unit vectors.
   - `Σᵢ ‖y⁽ⁱ⁾‖²` for the top-`k` basis is at least that of random
     orthonormal `k`-bases.
   - `reconstruction_error` on the training data equals the sum of the
     discarded eigenvalues; with all components kept it is 0 and
     `inverse_transform(transform(X))` returns `X`.
3. **Solvers agree.** `"svd"` and `"eig"` give the same components and
   variances to `1e-8` on well-conditioned data.
4. **Behaviour.** Whitened training outputs have covariance `I`; scaled
   PCA is invariant to rescaling a feature; a constant feature does not
   produce NaN; shapes; invalid arguments, `k > min(n, p)` and
   `transform` before `fit` raise; inputs not modified.

## Code walkthrough

Read `fit` first; it calls the two solvers and `_choose_k`.

### `PCA.__init__`

Validates eagerly, so a bad argument fails at construction rather than in
`fit`: the solver name, an int `n_components ≥ 1`, or a float strictly
inside `(0, 1)`. A `bool` is rejected explicitly because `True` is an
`int` in Python and would otherwise mean "one component".

### `PCA.fit(X)`

```python
mean_, scale_ = standardize(X, scale)        # μ, σ (σ = 1 without scale)
Z = (X − μ) / σ                              # the notes' normalisation
values, vectors = _eigen_svd(Z) or _eigen_eig(Z)
ratio = values / values.sum()
k = _choose_k(ratio, n_components, min(n, p))
```

then keeps the first `k` rows of `vectors` as `components_` and the first
`k` eigenvalues as `explained_variance_`. Both solvers return all
`min(n, p)` eigenpairs, so `total_variance_` (the denominator of the
ratios) is `tr Σ` whatever `k` is, which is how scikit-learn defines the
ratio as well. With `n < p` the covariance has only `n` non-zero
eigenvalues (strictly, `n − 1` after centring), so more components than
`min(n, p)` would be meaningless.

Whitening is checked here, not in `transform`: a kept `λⱼ` that is zero
relative to `λ₁` would make `transform` divide by zero, so `fit` refuses
it and says to lower `n_components`.

### `_eigen_svd(Z)`: the default solver

```python
_, s, Vt = svd(Z, full_matrices=False)       # Z = U diag(s) Vᵀ
return s**2 / n, flip_signs(Vt)
```

`Σ = ZᵀZ/n = V diag(s²/n) Vᵀ`, so the rows of `Vᵀ` are the eigenvectors of
`Σ` and `λⱼ = sⱼ²/n`, already in decreasing order. Forming `ZᵀZ` squares
the condition number; the SVD works on `Z` directly, so small eigenvalues
keep their relative accuracy. `singular_values_` is recomputed as
`√(nλ)`, which is `s` for this solver and the same quantity for `"eig"`.

### `_eigen_eig(Z)`: the notes' recipe

`top_eigh(covariance(Z), min(n, p))`: build `Σ`, take its top eigenpairs.
Line for line the notes' "top `k` eigenvectors of `Σ`". On
well-conditioned data the two solvers agree to `1e-8` (a test).

### `_choose_k(ratio, n_components, max_k)`

`None` gives `max_k`. An int is checked against `max_k` (the error is
raised here because only `fit` knows `n` and `p`). A float `f` gives
`searchsorted(cumsum(ratio), f, side="right") + 1`, the first `k` whose
cumulative ratio is strictly greater than `f`, scikit-learn's rule; it is
capped at `max_k` in case round-off leaves the cumulative sum a hair
below 1.

### `transform`, `inverse_transform`, `reconstruction_error`

```python
Y = ((X − μ)/σ) @ Ukᵀ          # yⱼ = uⱼᵀ x, the notes' y⁽ⁱ⁾
Y /= √λ                        # whitening only
X̂ = (Y @ Uk) * σ + μ          # (multiply Y by √λ first when whitening)
```

`Y @ Uk` is `Σⱼ yⱼ uⱼ`, the orthogonal projection of the normalised `x`
onto `span(u₁..u_k)`, since the `uⱼ` are orthonormal. `reconstruction_error`
is the mean of `‖x − x̂‖²`. On the training data (with `scale=False`) the
residual of each `x` is its component along `u_{k+1}..u_d`, so the mean
squared residual is `λ_{k+1} + … + λ_d`: the notes' second derivation (PCA
minimises the projection error), checked by a test.

### What the tests show

- Components (same signs), ratios, singular values, `transform` and
  `inverse_transform` match scikit-learn's `PCA(svd_solver="full")` to
  `1e-8`, on tall and wide data and for every `k`; `explained_variance_`
  is scikit-learn's times `(n − 1)/n`; whitened outputs are scikit-learn's
  times `√(n/(n − 1))`, with covariance exactly `I`.
- `u₁` gives a projected variance of `λ₁`, more than any of 1000 random
  unit vectors; the top-3 basis keeps more of `Σᵢ ‖y⁽ⁱ⁾‖²` than 200 random
  orthonormal 3-bases; the reconstruction error is the discarded
  variance.
- Scaled PCA does not change when a feature's units change.

### Changes from the design

None.
