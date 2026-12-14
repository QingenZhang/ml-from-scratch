# `experiments/decomp_pca_ica.py`

Status: Walkthrough done
Module: 9, PCA and ICA (the module's experiment)
Derivation: notes ch. 12 (PCA: directions of maximum variance) and
ch. 13 (ICA: the cocktail party, its ambiguities, and why the sources
must be non-Gaussian)

## Purpose

Produce Module 9's figure. It puts the two methods side by side on the
problem where they differ, and shows the limits of ICA that 13.1 and the
footnote on the source density describe.

Three panels:

- **(a) PCA and ICA directions on the same 2-d data.** Two independent
  Laplace sources mixed by a non-orthogonal `A`. The scatter shows the
  data with PCA's two directions `u₁, u₂` (orthogonal, the directions of
  largest variance) and ICA's mixing directions (the columns of
  `mixing_`, which line up with the true columns of `A`, drawn dashed,
  and need not be orthogonal). The point: both find "a new basis" (ch.
  13's first line), with different goals.
- **(b) The cocktail party.** Three super-Gaussian "voices" (bursts of
  tones under a random on/off envelope, heavy-tailed like speech), mixed
  by a random `A` into three "microphones". Four groups of traces over a
  short time window: the true sources, the mixtures, ICA's recovered
  sources (matched to the true ones by largest `|corr|`, with sign and
  scale fixed for display), and PCA's whitened components, each labelled
  with its `|corr|` to the source it is matched to. PCA decorrelates but
  does not separate; ICA separates.
- **(c) Which sources the notes' ICA can separate.** `amari_distance`
  (0 = perfect separation up to order, scale and sign) of `W_total A`
  after each epoch, for 3 sources drawn from a Laplace, a uniform and a
  Gaussian distribution (unit variance, same `A`, same start). Laplace
  goes to near 0; Gaussian stays high (13.1: any rotation fits equally
  well); uniform also stays high, because the sigmoid density assumes
  heavy tails (the footnote: substitute a better density when you know
  one).

**What to predict before running.** In (a), how far apart are `u₁` and
the first ICA direction? In (b), does PCA recover any voice? In (c),
which of the three curves goes to zero?

Out of scope: real audio, other ICA algorithms, choosing the number of
components.

## Structures

### Notation

| Code | Notes | Meaning |
|---|---|---|
| `A` | `A` (13) | True mixing matrix |
| `S`, `X` | `s⁽ⁱ⁾`, `x⁽ⁱ⁾` | Sources and mixtures, `(n, d)` rows |
| `amari_distance(W_total A)` | not in the notes | Separation error up to the 13.1 ambiguities |

### Public interface

```python
KINDS = ("laplace", "uniform", "gaussian")
def mixing_matrix(d, rng, cond_max=5.0) -> np.ndarray
def iid_sources(kind, n, d, rng) -> np.ndarray
def voices(n=4000, rng=None) -> tuple[np.ndarray, np.ndarray]
def match(S, S_hat) -> tuple[np.ndarray, np.ndarray, np.ndarray]
def separation_curves(n=2000, d=3, seed=0, epochs=60, batch_size=10) -> dict[str, np.ndarray]
def plot(path, seed=0, epochs=60) -> None
def main(argv=None) -> None
```

### Class and function reference

#### `mixing_matrix(d, rng, cond_max=5.0)`

A random Gaussian `(d, d)` mixing matrix, redrawn until its condition
number is at most `cond_max`, so every figure run is a fair problem.

#### `iid_sources(kind, n, d, rng)`

`(n, d)` independent zero-mean, unit-variance samples from `kind`:
`"laplace"` (scale `1/√2`), `"uniform"` (on `[−√3, √3]`) or
`"gaussian"`. Raises `ValueError` for an unknown kind.

#### `voices(n=4000, rng=None)`

Three synthetic "voices": a tone of a different frequency for each
voice, multiplied by a random on/off envelope (segments of random
length, on with probability 0.4), plus a little noise, each scaled to
unit variance. Silences make them heavy-tailed (positive excess
kurtosis), like speech. Returns `S` `(n, 3)` and the time axis `t`
`(n,)`.

#### `match(S, S_hat)`

Pairs each true source with the recovered source of largest `|corr|`
(greedy over the `|corr|` matrix, largest first, so the pairing is a
permutation). Returns the permutation, the signed correlations of the
pairs and the `|corr|` matrix. Used to display recovered sources next to
the right true source with the right sign.

#### `separation_curves(n=2000, d=3, seed=0, epochs=60, batch_size=10)`

For each kind in `KINDS`: draw sources, mix with one `mixing_matrix`,
centre and whiten (`decomp.base`), run `decomp.ica.sga` from one random
orthogonal start for `epochs` epochs (`tol = 0`), and return
`amari_distance(W_t K A)` for every epoch `t`, keyed by kind.

#### `plot(path, seed=0, epochs=60)`

Draws the three panels and saves the figure.

#### `main(argv=None)`

Command line: `python experiments/decomp_pca_ica.py [--out PATH]
[--seed N] [--epochs N]`, default output `experiments/decomp_pca_ica.png`.

### Contracts

- Deterministic for a given `seed`.
- Runs in well under a minute on a laptop.

### Dependencies

NumPy, matplotlib (imported inside `plot`); `mlfs.decomp.pca.PCA`,
`mlfs.decomp.ica` (`ICA`, `sga`, `amari_distance`), `mlfs.decomp.base`.

## Tests

`tests/test_experiment_decomp_pca_ica.py`: `iid_sources` shapes, zero
mean and unit variance for each kind, unknown kind raises; `voices` has
positive excess kurtosis in every column; `match` recovers a known
permutation and signs; `separation_curves` (`n = 2000`, 40 epochs) ends
below 0.1 for Laplace and above 0.1 for Gaussian; `plot` writes a non-empty PNG.

## Code walkthrough

### Data: `mixing_matrix`, `iid_sources`, `voices`

`mixing_matrix` redraws a Gaussian matrix until its condition number is
at most 5, so that a failure in panel (c) is about the sources, not about
an almost-singular `A`. `iid_sources` scales each distribution to unit
variance (Laplace scale `1/√2`, uniform on `±√3`), so the three curves
in (c) differ only in the shape of the distribution. `voices` builds each
voice as a sine of its own frequency (23, 57, 101 cycles over the clip,
random phase) times an envelope of random-length segments that are on
with probability 0.4, plus noise of standard deviation 0.02; the long
silences make the marginal distribution peaked at 0 with heavy tails
(positive excess kurtosis, a test), the kind of source the sigmoid
density suits.

### `match(S, S_hat)`

Builds the `d × d` correlation block between true and recovered sources,
then repeatedly takes the largest remaining `|corr|`, pairs that row and
column, and blanks them out. Greedy is enough here (and exact when ICA
worked, since each row then has one large entry). It returns the signed
correlations so the plot can flip each recovered source to the true sign.

### `separation_curves`

One `A` and one orthogonal start `W0` for all three kinds. Each kind is
mixed, centred and whitened, and `decomp.ica.sga` runs with `tol = 0`
for a fixed number of epochs, mini-batches of 10 (fast, same fixed point
as the notes' rule). `W_path` holds `W` after each epoch, and each is
turned into `amari_distance(W K A)`: `W K` is the full unmixing matrix
applied to the centred mixtures, so `W K A` is the map from true to
recovered sources.

### `plot`

- (a) Uses a fixed `A2` with non-orthogonal columns (one stretched by 2)
  so the two answers visibly differ. PCA arrows are `uⱼ` scaled by
  `2.5√λⱼ`; ICA arrows are the normalised columns of `mixing_`, each
  flipped to point along the true column it is closest to (sign is one
  of ICA's ambiguities). Axis limits come from the 99.5% quantile, since
  Laplace samples have a few far outliers.
- (b) Four groups of three traces, each offset vertically, over the first
  1200 samples. Recovered sources (ICA, and PCA with `whiten=True`) are
  reordered and sign-flipped by `match`, rescaled to unit variance, and
  labelled with their `|corr|` to the true source.
- (c) The three curves of `separation_curves`.

### What the figure shows (seed 0)

- (a) ICA's directions sit on the dashed true mixing directions; PCA's
  are orthogonal and lie between them.
- (b) ICA recovers all three voices with `|corr|` 1.00; PCA's whitened
  components are still mixtures (`|corr|` 0.77 to 0.89).
- (c) Laplace sources reach an Amari distance of about 0.02 in about 30
  epochs. Gaussian sources stay high, as 13.1 predicts. Uniform sources
  do not just fail to separate: their distance *rises*, from 0.46 at the
  start to about 0.69, so the sigmoid model actively prefers mixtures of
  sub-Gaussian sources (a sum of uniforms is closer to the heavy-tailed
  model than a single uniform is).

### Changes from the design

- The test of `separation_curves` runs `n = 2000` for 40 epochs; the
  smaller problem first planned (`n = 1000`, 30 epochs) had not finished
  separating the Laplace sources (Amari about 0.12).
