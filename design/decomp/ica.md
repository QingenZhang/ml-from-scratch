# `mlfs/decomp/ica.py`

Status: Walkthrough done
Module: 9, PCA and ICA
Derivation: `notes/decomp.md` (notes ch. 13: the model `x = As`, the
density `p(x) = Πⱼ p_s(wⱼᵀx)·|W|`, the sigmoid-CDF source density and
Bell and Sejnowski's stochastic gradient ascent rule)

## Purpose

The notes' independent components analysis (ch. 13), the "cocktail
party" problem. The data are `x⁽ⁱ⁾ = A s⁽ⁱ⁾` for an unknown square mixing
matrix `A` and sources `s⁽ⁱ⁾ ∈ ℝᵈ` whose coordinates are independent. The
goal is the unmixing matrix `W = A⁻¹`, so that `s⁽ⁱ⁾ = W x⁽ⁱ⁾`.

The notes' algorithm is maximum likelihood:

- Each source has density `p_s(s) = g'(s)`, the derivative of the sigmoid
  `g(s) = 1/(1 + e⁻ˢ)` (the logistic density, heavier-tailed than a
  Gaussian). With independent sources and the change-of-variables formula
  `p_x(x) = p_s(Wx)·|W|` (13.2), the log likelihood is
  ```
  ℓ(W) = Σᵢ ( Σⱼ log g'(wⱼᵀx⁽ⁱ⁾) + log |W| ).
  ```
- Its gradient, using `∇_W |W| = |W| (W⁻¹)ᵀ`, gives the stochastic
  gradient ascent rule for one example `x⁽ⁱ⁾`:
  ```
  W := W + α ( (1 − 2g(Wx⁽ⁱ⁾)) x⁽ⁱ⁾ᵀ + (Wᵀ)⁻¹ ),
  ```
  where `g` acts entrywise on the vector `Wx⁽ⁱ⁾`.
- After convergence, `s⁽ⁱ⁾ = W x⁽ⁱ⁾`.

Choices the notes leave open, and what the code does:

- **Centring.** The notes assume zero-mean data (the logistic density has
  mean 0, so `E[x] = A E[s] = 0`). `fit` subtracts the mean, as the
  footnote says to.
- **Whitening (`whiten=True`, default).** Not in the notes. The data are
  first multiplied by the PCA whitening matrix `K` (`base.whitening_matrix`),
  so `z = K(x − μ)` has covariance `I`. The unmixing matrix still to be
  found is then close to orthogonal, which makes the plain gradient rule
  far better conditioned and less sensitive to the learning rate. The
  model and the update are unchanged: ICA runs the notes' rule on `z`,
  and the overall unmixing matrix is `W_total = W K`. With
  `whiten=False`, the rule runs on the centred `x` as in the notes.
- **Order of the examples.** The notes advise visiting the examples "in a
  randomly permuted order"; each epoch shuffles them (`seed`).
- **Mini-batches.** `batch_size = 1` (default) is the notes' rule
  exactly. A larger batch averages the first term over the batch,
  `W := W + α ( (1/b) Σ_{i∈B} (1 − 2g(Wx⁽ⁱ⁾)) x⁽ⁱ⁾ᵀ + (Wᵀ)⁻¹ )`, which is
  stochastic gradient ascent on `ℓ(W)/n`; `batch_size = n` is full-batch
  gradient ascent, for which `ℓ` rises monotonically at a small `α`.
- **Start.** A random orthogonal matrix from `seed` (orthogonal so it is
  well conditioned and, on whitened data, already a whitened unmixing
  matrix), or the caller's `w_init`.
- **When to stop.** After an epoch whose average log likelihood changed by
  at most `tol`, or after `max_iter` epochs.

What ICA cannot recover (13.1): the order of the sources (a permutation)
and their scale and sign. `amari_distance(W A)` measures recovery up to
exactly those ambiguities, and the tests use it. And the sources must be
non-Gaussian: with Gaussian sources any rotation of `W` fits equally
well. The sigmoid density is also a modelling choice: it is
super-Gaussian (heavy-tailed, like speech), and the notes' footnote says
to substitute a better density when one is known. With sub-Gaussian
sources (e.g. uniform) it fails to separate them; the experiment shows
this.

Callers: the tests, the Module 9 experiment, users.

Out of scope: FastICA and other contrast functions, non-square
(`n_components < d`) ICA, natural-gradient updates, learning-rate
schedules, other source densities.

## Structures

### Notation

| Code | Notes (ch. 13) | Meaning |
|---|---|---|
| `p` (features) | `d` | Number of microphones = number of sources |
| `sources` (`transform` output) | `s⁽ⁱ⁾` | Recovered sources, `(n, d)` |
| `components_` | `W` | Unmixing matrix applied to centred `x`, `(d, d)`, row `j` is `wⱼᵀ` |
| `mixing_` | `A = W⁻¹` | |
| `unmixing_` | `W` in whitened space | Equal to `components_` when `whiten=False` |
| `whitening_` | not in the notes | `K`, identity when `whiten=False` |
| `lr` | `α` | Learning rate |
| `log_density(s)` | `log g'(s)` | Log of the logistic density |
| `log_likelihood(W, X)` | `ℓ(W)/n` | An average, like the GMM's `score` |
| `log_likelihood_history_` | `ℓ(W)/n` per epoch | |

### Public interface

```python
@dataclass(frozen=True)
class SGAResult:
    W: np.ndarray            # (d, d)
    history: np.ndarray      # (n_iter + 1,), ℓ(W)/n at the start and after each epoch
    W_path: np.ndarray       # (n_iter + 1, d, d)
    n_iter: int
    converged: bool

def log_density(s) -> np.ndarray
def log_likelihood(W, X) -> float
def log_likelihood_grad(W, X) -> np.ndarray                 # (d, d)
def sga(X, W, lr=0.01, max_iter=200, batch_size=1, tol=1e-4, rng=None) -> SGAResult
def amari_distance(P) -> float

class ICA:
    def __init__(self, whiten=True, lr=0.01, max_iter=200, batch_size=1, tol=1e-4,
                 w_init=None, seed=None): ...
    def fit(self, X) -> "ICA": ...
    def transform(self, X) -> np.ndarray: ...           # (m, d)
    def fit_transform(self, X) -> np.ndarray: ...       # (n, d)
    def inverse_transform(self, S) -> np.ndarray: ...   # (m, d)
    def score(self, X) -> float: ...                    # ℓ(W)/m
```

### Class and function reference

#### `log_density(s)`

`log g'(s)`, the log of the source density, computed stably as
`log g(s) + log g(−s)` (since `g'(s) = g(s)(1 − g(s))` and
`1 − g(s) = g(−s)`) with `core.numerics.log_sigmoid`, so it does not
overflow for large `|s|`.

- **Arguments:** `s`, any shape.
- **Returns:** an array of the same shape.

#### `log_likelihood(W, X)`

The notes' log likelihood divided by `n`:
`(1/n) Σᵢ Σⱼ log g'(wⱼᵀx⁽ⁱ⁾) + log |det W|`.

- **Arguments:** `W` `(d, d)`, `X` `(n, d)` (centred, or whitened).
- **Returns:** a float; `−inf` if `W` is singular.

#### `log_likelihood_grad(W, X)`

The gradient of `log_likelihood` with respect to `W`, the batch form of
the notes' rule: `(1/n) Σᵢ (1 − 2g(Wx⁽ⁱ⁾)) x⁽ⁱ⁾ᵀ + (Wᵀ)⁻¹`.

- **Arguments, returns:** as `log_likelihood`; returns `(d, d)`.
- **Raises:** `numpy.linalg.LinAlgError` if `W` is singular.

#### `SGAResult` (dataclass)

The outcome of one run of `sga`: the final `W`, the average log
likelihood before the first epoch and after each one, every epoch's `W`
(for the experiment's convergence plots), the number of epochs, and
whether it stopped on `tol`.

#### `sga(X, W, lr=0.01, max_iter=200, batch_size=1, tol=1e-4, rng=None)`

The notes' stochastic gradient ascent, from the starting `W` (not
modified), in epochs over a fresh random permutation of the rows.

- **Arguments:** `X` `(n, d)` data the rule runs on (centred or
  whitened); `W` `(d, d)` start; `lr > 0` is `α`; `max_iter` the most
  epochs; `batch_size` in `1..n`; `tol ≥ 0`; `rng` a `Generator` or seed.
- **Returns:** an `SGAResult`.

#### `amari_distance(P)`

The Amari index of a square matrix, a number in `[0, 1]` that is 0
exactly when `P` is a permutation matrix times a diagonal matrix
(Amari, Cichocki and Yang, 1996). With `P = W_total A` it measures how
well ICA undid the mixing, ignoring the order, scale and sign of the
sources, which are the ambiguities of 13.1:
`(1/(2d(d−1))) [Σᵢ (Σⱼ |pᵢⱼ| / maxⱼ |pᵢⱼ| − 1) + Σⱼ (Σᵢ |pᵢⱼ| / maxᵢ |pᵢⱼ| − 1)]`.

- **Arguments:** `P` `(d, d)`, `d ≥ 2`.
- **Returns:** a float in `[0, 1]`.

#### `ICA` (class)

Independent components analysis by the notes' maximum-likelihood rule.
Use it to separate `d` linearly mixed, independent, non-Gaussian
(heavy-tailed) signals given `d` mixtures of them.

- `__init__(whiten=True, lr=0.01, max_iter=200, batch_size=1, tol=1e-4,
  w_init=None, seed=None)`: as `sga`, plus `whiten` (see Purpose),
  `w_init` an optional `(d, d)` start (in whitened space when
  whitening) and `seed` for the start and the shuffling. Raises
  `ValueError` for `lr ≤ 0`, `max_iter < 1`, `batch_size < 1` or
  `tol < 0`.
- `fit(X)`: checks `X`, centres it (`base.standardize`), whitens it if
  asked (`base.whitening_matrix`), runs `sga` from the start and stores
  the fields below. Raises `ValueError` if `w_init` has the wrong shape,
  if `batch_size > n`, or (when whitening) if the data cannot be
  whitened. Returns `self`.
- `transform(X)`: the recovered sources `(X − μ) W_totalᵀ`, `(m, d)`.
- `fit_transform(X)`: `fit(X).transform(X)`.
- `inverse_transform(S)`: back to the mixtures, `S Aᵀ + μ`.
- `score(X)`: `log_likelihood(W_total, X − μ)`, the average log
  likelihood of `X` under the fitted model (higher is better).

#### Internal helpers

| Helper | What it does |
|---|---|
| `_random_orthogonal(d, rng)` | The `Q` of the QR factorisation of a Gaussian `(d, d)` matrix, signs fixed so it is uniformly distributed |
| `ICA._check_fitted()` | `RuntimeError` before `fit` |

### Classes and data structures

| Field | Type | Meaning |
|---|---|---|
| `mean_` | `(d,)` | `μ` |
| `whitening_` | `(d, d)` | `K` (identity if `whiten=False`) |
| `unmixing_` | `(d, d)` | `W` found by `sga`, acting on whitened data |
| `components_` | `(d, d)` | `W_total = unmixing_ @ whitening_`, acting on centred `x` |
| `mixing_` | `(d, d)` | `A = W_total⁻¹` |
| `log_likelihood_history_` | `(n_iter_ + 1,)` | `ℓ(W_total)/n` of the training data per epoch |
| `n_iter_`, `converged_` | int, bool | Epochs run; stopped on `tol` |
| `n_features_in_` | int | `d` |

`log_likelihood_history_` is reported for `x`, not for the whitened `z`:
since `W_total = W K`, `ℓ_x(W_total)/n = ℓ_z(W)/n + log |det K|`, a
constant shift of the history `sga` records.

### Contracts

- Square ICA only: as many sources as features.
- Sources are recovered up to permutation, scale and sign (13.1); no
  attempt is made to order or normalise them.
- `X` and `w_init` are copied, never modified.
- The same `seed` gives the same result.

### Dependencies

NumPy; `mlfs.decomp.base` (`standardize`, `whitening_matrix`);
`mlfs.core.numerics` (`sigmoid`, `log_sigmoid`); `mlfs.core.validation`
(`check_X`). Imports no other model file.

## Tests

`tests/test_ica.py`. The main data: `n = 2000` samples of `d = 3`
independent Laplace sources, mixed by a random well-conditioned `A`.

1. **Gradient check.** `log_likelihood_grad` matches
   `core.gradcheck.check_grad` on `log_likelihood` at random `W`.
   `log_density` matches `log(g(s)(1 − g(s)))` where that is finite, and
   integrates to 1.
2. **Separation (the notes' claim).** On Laplace sources `ICA` reaches
   `amari_distance(components_ @ A) < 0.05`, and every true source has a
   recovered source with `|corr| > 0.99`; with and without whitening; with
   `batch_size = 1` and with mini-batches.
3. **Agreement with scikit-learn.** The sources recovered by `ICA` and by
   `sklearn.decomposition.FastICA` (a different algorithm for the same
   model) match one-to-one with `|corr| > 0.99`.
4. **Maximum likelihood.**
   - Full-batch ascent (`batch_size = n`, small `lr`): `ℓ` never
     decreases, and at the end the gradient is near zero.
   - At the fitted `W`, `score` is higher than at the identity and at
     random orthogonal `W` (in whitened space).
   - The history's offset: `log_likelihood_history_[-1]` equals
     `score(X_train)`.
5. **The ambiguities.** `log_likelihood` is unchanged by permuting the
   rows of `W` and by flipping their signs (the density is symmetric); on
   Gaussian sources the separation fails (`amari_distance` stays large),
   and so does it on uniform sources with the sigmoid density.
6. **`amari_distance`.** 0 for `P·D` with `P` a permutation and `D`
   diagonal, positive otherwise, at most 1.
7. **Behaviour.** `inverse_transform(transform(X))` returns `X`; shapes;
   invalid arguments, `batch_size > n`, rank-deficient data and
   `transform` before `fit` raise; inputs not modified; same seed, same
   result.

## Code walkthrough

Read the three functions of the model first (`log_density`,
`log_likelihood`, `log_likelihood_grad`), then `sga` (the notes' rule),
then `ICA.fit` (centring, whitening, the start).

### `log_density(s)`

```python
return log_sigmoid(s) + log_sigmoid(−s)      # log g(s) + log(1 − g(s)) = log g'(s)
```

The naive `log(g(s)·(1 − g(s)))` loses all digits once `|s| ≳ 35`
(`1 − g(s)` rounds to 0); `core.numerics.log_sigmoid` is
`−logaddexp(0, −s)`, exact for any `s`. The density integrates to 1 (a
test).

### `log_likelihood(W, X)` and `log_likelihood_grad(W, X)`

```python
sign, logdet = slogdet(W)                    # log |det W| without overflow
ℓ/n = log_density(X @ Wᵀ).sum() / n + logdet
∇ = (1 − 2·sigmoid(X @ Wᵀ))ᵀ @ X / n + inv(W)ᵀ
```

`X @ Wᵀ` has row `i` equal to `W x⁽ⁱ⁾`, so `(1 − 2g(XWᵀ))ᵀ X` is
`Σᵢ (1 − 2g(Wx⁽ⁱ⁾)) x⁽ⁱ⁾ᵀ`, the notes' first term summed over examples. The
second term is the derivative of `log |det W|`, `(W⁻¹)ᵀ`, from the notes'
`∇_W |W| = |W|(W⁻¹)ᵀ`. Where does `1 − 2g` come from? `d/ds log g'(s) =
g''(s)/g'(s) = 1 − 2g(s)`, since `g' = g(1 − g)`. `slogdet` returns sign 0
for a singular `W`, which becomes `−inf`. The gradient passes
`core.gradcheck` to `1e-7`.

### `sga(X, W, lr, max_iter, batch_size, tol, rng)`

```python
for epoch in range(max_iter):
    order = rng.permutation(n)                       # the notes' shuffled order
    for each batch B of `order`:
        W += lr * ((1 − 2g(X_B Wᵀ))ᵀ X_B / |B| + inv(W)ᵀ)
    history.append(log_likelihood(W, X)); path.append(W.copy())
    stop if |mean(history[-5:]) − mean(history[-10:-5])| ≤ tol
```

With `batch_size = 1` the update is exactly the notes' rule for one
example. The inverse is recomputed every step (a `d × d` inverse is cheap
at `d = 3`, and `W` changes every step). `ℓ` and `W` are recorded once per
epoch, not per step, so the history is cheap.

The stopping rule compares means over windows of 5 epochs (see Changes
from the design): with a constant learning rate, per-example SGA never
settles, and `ℓ/n` jitters by about `1e-3` per epoch around its maximum.

### `amari_distance(P)`

```python
P = |P|
rows = (P / P.max(axis=1)).sum(axis=1) − 1     # 0 iff each row has one non-zero
cols = (P / P.max(axis=0)).sum(axis=0) − 1     # 0 iff each column has one non-zero
return (rows.sum() + cols.sum()) / (2d(d − 1))
```

Each row (column) term is in `[0, d − 1]`, so the normalisation puts the
result in `[0, 1]`, with 1 for a matrix of equal entries. Dividing by the
row and column maxima makes it blind to scaling, the absolute value to
sign, and summing rows and columns to their order: the three ambiguities
of 13.1.

### `ICA.fit(X)`

```python
Xc = X − μ                                    # notes: zero-mean data
K = whitening_matrix(Xc) if whiten else I
W0 = _random_orthogonal(d, rng) or w_init
run = sga(Xc Kᵀ, W0, …, rng)                  # the same rng: start, then shuffles
components_ = run.W @ K                       # s = W K (x − μ)
mixing_ = inv(components_)
log_likelihood_history_ = run.history + log|det K|
```

The history shift is the change of variables: `log |det(WK)| = log |det W|
+ log |det K|`, and the sources `W K x` are the same either way, so the
log-likelihood of `x` under `W K` is that of `z = Kx` under `W` plus a
constant. With it, `log_likelihood_history_[-1] == score(X_train)` (a
test). `_random_orthogonal` multiplies `Q` by the signs of `diag(R)` so
the start is drawn uniformly over orthogonal matrices, not biased by
NumPy's QR sign convention.

### `transform`, `inverse_transform`, `score`

`(X − μ) @ components_ᵀ`, `S @ mixing_ᵀ + μ` and
`log_likelihood(components_, X − μ)`. `inverse_transform(transform(X))`
returns `X` to `1e-10`.

### What the tests show

- On three mixed Laplace sources, every variant (whitened or not,
  per-example or mini-batch) reaches an Amari distance below 0.05 and
  each true source has a recovered one with `|corr| > 0.99`; the sources
  match scikit-learn's `FastICA` (a different algorithm for the same
  problem) one-to-one with `|corr| > 0.99`.
- Full-batch ascent never decreases `ℓ` and ends with a gradient below
  `1e-3`; the fitted `W` beats the identity and 20 random orthogonal
  starts in likelihood.
- `ℓ` is unchanged by permuting and sign-flipping the rows of `W`; ICA
  fails (Amari > 0.15 from three starts) on Gaussian sources and on
  uniform ones.
- Without whitening, the notes' exact setup, per-example SGA still
  separates the sources but needs about ten times as many epochs (about
  130 against 14 at `lr = 0.01`), and on a badly conditioned `A`
  (condition number about 100) it did not separate them in 200 epochs,
  while the whitened version did. That is why `whiten=True` is the
  default; the tests use `A` with condition number below 5.

### Changes from the design

- **Stopping rule.** The design stopped after one epoch whose `ℓ/n`
  changed by at most `tol`. In practice the per-epoch change of
  per-example SGA is noise of order `1e-3` that occasionally comes out
  tiny, so runs stopped early by luck (once after 10 epochs with an Amari
  distance of 0.05). `sga` now compares the mean of `ℓ/n` over the last 5
  epochs with the mean over the 5 before (`_WINDOW = 5`), so it needs at
  least 10 epochs and stops when the trend, not one epoch, has flattened.
  The default `tol = 1e-4` is unchanged.
- **Full-batch test.** It uses `lr = 0.5` and up to 1000 epochs (instead
  of a small `lr`) so the gradient gets below `1e-3`; `ℓ` is still
  monotone at that step size.
