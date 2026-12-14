# `experiments/nn_mnist.py`

Status: Walkthrough done
Module: 5, neural network
Derivation: `notes/nn.md`

## Purpose

The Module 5 figure, and the plan's verification "above 97% test accuracy
on MNIST". It trains `nn.MLPClassifier` on the full MNIST training set
(60,000 images of 28×28 = 784 pixels, scaled to `[0, 1]`) and evaluates
on the 10,000 test images, in two panels:

- **(a) Momentum.** The training loss per epoch of the same network
  (one hidden layer of 256 ReLU units) trained with plain minibatch SGD
  (`momentum = 0`) and with heavy-ball momentum `0.9`, at the same `lr`
  and the same minibatch order. Log-scale y axis; the legend gives each
  run's final test accuracy. The property shown: at the same step size,
  momentum moves faster through the flat, ill-conditioned directions of
  the loss (its effective step is about `lr / (1 − momentum)`).
- **(b) Width.** Final test accuracy against the number of hidden units
  (`hidden_sizes = (m,)` for `m` in 16, 32, 64, 128, 256, 512), with
  momentum, and a dashed line at the plan's 97% target. The property
  shown: a single hidden layer passes 97% once it is wide enough, and
  extra width gives diminishing returns.

MNIST is downloaded once into `data/mnist/` (git-ignored) from the
public mirror `storage.googleapis.com/cvdf-datasets/mnist/` and parsed
with NumPy, so the experiment needs neither scikit-learn nor a deep
learning package.

```
python experiments/nn_mnist.py [--out PATH] [--epochs N] [--seed N] [--data-dir DIR]
```

Out of scope: hyperparameter search, learning-rate schedules, data
augmentation, convolutional networks.

## Structures

### Notation

As `design/nn/mlp.md`; `lr` is the notes' learning rate `α`.

### Public interface

```python
MIRROR: str
FILES: dict[str, str]
WIDTHS: tuple[int, ...]

def parse_idx(raw: bytes) -> np.ndarray: ...
def load_mnist(data_dir=Path("data/mnist")) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]: ...
def momentum_runs(X, y, X_test, y_test, epochs=15, seed=0, hidden=256) -> dict: ...
def width_sweep(X, y, X_test, y_test, widths=WIDTHS, epochs=15, seed=0) -> dict: ...
def plot(momentum, widths, out) -> None: ...
def main(argv=None) -> None: ...
```

### Class and function reference

#### `parse_idx(raw)`

Decodes the IDX format MNIST is distributed in: a 4-byte magic number
(two zero bytes, a type code `0x08` for unsigned bytes, and the number
of dimensions), one big-endian `uint32` per dimension, then the data.

- **Arguments:** `raw`, the decompressed file contents.
- **Returns:** a `uint8` array with the stored shape.
- **Raises:** `ValueError` on a bad magic number, a type code other
  than `0x08`, or a length that does not match the shape.

#### `load_mnist(data_dir=Path("data/mnist"))`

Downloads the four gzip files (`FILES`) from `MIRROR` into `data_dir` if
they are missing, then parses them.

- **Returns:** `(X_train (60000, 784), y_train (60000,), X_test
  (10000, 784), y_test (10000,))`, `X` as float64 in `[0, 1]` (pixel /
  255), `y` as int labels 0 to 9.
- **Raises:** `urllib.error.URLError` if a download fails; `ValueError`
  from `parse_idx`.

#### `momentum_runs(X, y, X_test, y_test, epochs=15, seed=0, hidden=256)`

Trains two `MLPClassifier(hidden_sizes=(hidden,))` networks that differ
only in `momentum` (0 and 0.9), with the module constants `LR` and
`BATCH`.

- **Returns:** a dict keyed by momentum value, each entry
  `{"loss_curve": (epochs + 1,), "test_accuracy": float}`.

#### `width_sweep(X, y, X_test, y_test, widths=WIDTHS, epochs=15, seed=0)`

Trains one network per hidden width, momentum 0.9.

- **Returns:** `{"widths": (len(widths),) int, "test_accuracy":
  (len(widths),) float}`.

#### `plot(momentum, widths, out)`

Draws panels (a) and (b) from the two result dicts and saves the figure
to `out` (PNG, 150 dpi).

#### `main(argv=None)`

Parses the command line, loads MNIST, runs both experiments, prints a
one-line summary per run and calls `plot`. Default output
`experiments/nn_mnist.png`.

#### Internal helpers

| Helper | What it does |
|---|---|
| `_download(url, path)` | Fetches one file with `urllib.request` into `path` (via a temporary name, so an interrupted download is not mistaken for a complete one) |
| `_train(X, y, X_test, y_test, **kwargs)` | Fits one `MLPClassifier` and returns `(model, test accuracy)` |

### Contracts

- Deterministic for a given `--seed`.
- The functions take data as arguments, so the shape test runs them on a
  small synthetic set without downloading anything.
- The figure and this doc are committed; `data/` is not.

### Dependencies

NumPy, matplotlib; `mlfs.nn.mlp` (`MLPClassifier`). Standard library
`gzip`, `urllib.request`, `struct`.

## Tests

`tests/test_experiment_nn_mnist.py`, with no network access:

1. `parse_idx` round-trips a small `uint8` array written in IDX format,
   and rejects a bad magic number, a wrong type code and a truncated
   payload.
2. `momentum_runs` and `width_sweep` on a small synthetic 3-class set
   (2 epochs, tiny widths) return the documented keys and shapes, with
   accuracies in `[0, 1]`.
3. `plot` writes a non-empty PNG to a temporary path (skipped where
   matplotlib is not installed, as in CI, which installs only `.[test]`).

## Code walkthrough

### Loading: `parse_idx` and `load_mnist`

`parse_idx` reads the header with `struct.unpack(">{ndim}I")` (IDX
sizes are big-endian) and wraps the payload with `np.frombuffer` at the
header offset, so no bytes are copied until the reshape. It rejects a
bad magic number, any type code but `0x08`, and a payload whose length
does not match the shape. `load_mnist` downloads each missing file via
a `.part` name and an atomic rename, decompresses with `gzip`, and
scales pixels to `[0, 1]`.

### The runs

`_train` fits one `MLPClassifier(lr=LR, batch_size=BATCH, …)` and
returns it with its test accuracy. `momentum_runs` trains the
256-unit network twice, momentum 0 and 0.9; both use `seed`, so the
initial weights and the minibatch order are identical and momentum is
the only difference. `width_sweep` trains one network per width with
momentum 0.9.

`LR = 0.01` and `BATCH = 64` were chosen once by hand: with momentum
0.9 the effective step is about `lr / (1 − 0.9) = 0.1`, which trains
smoothly; plain SGD at the same `lr` is ten times more cautious.

### Results (seed 0, 15 epochs)

| Run | Final training loss | Test accuracy |
|---|---|---|
| 256 units, momentum 0 | 0.172 | 95.04% |
| 256 units, momentum 0.9 | 0.026 | 97.92% |

| Hidden units | 16 | 32 | 64 | 128 | 256 | 512 |
|---|---|---|---|---|---|---|
| Test accuracy | 94.94% | 96.95% | 97.48% | 97.83% | 97.92% | 97.96% |

The plan's 97% is passed from 64 hidden units up. The full run takes
about 4 minutes on four CPU cores.

### Changes from the design

- Panel (b)'s annotations show two decimals, so 96.95% is not printed
  as "97.0" next to the 97% line.
