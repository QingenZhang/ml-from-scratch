"""Module 5 figure: a one-hidden-layer MLP on MNIST (notes ch. 7).

(a) Training loss per epoch with plain minibatch SGD and with momentum 0.9, at
    the same learning rate and minibatch order.
(b) Test accuracy against the number of hidden units, with the plan's 97% target.

MNIST is downloaded once into ``data/mnist/`` (git-ignored) and parsed with NumPy.

    python experiments/nn_mnist.py [--out PATH] [--epochs N] [--seed N] [--data-dir DIR]

Design: ``design/experiments/nn_mnist.md``.
"""

from __future__ import annotations

import argparse
import gzip
import struct
import urllib.request
from pathlib import Path

import numpy as np

from mlfs.nn.mlp import MLPClassifier

MIRROR = "https://storage.googleapis.com/cvdf-datasets/mnist/"
FILES = {
    "X_train": "train-images-idx3-ubyte.gz",
    "y_train": "train-labels-idx1-ubyte.gz",
    "X_test": "t10k-images-idx3-ubyte.gz",
    "y_test": "t10k-labels-idx1-ubyte.gz",
}
WIDTHS = (16, 32, 64, 128, 256, 512)
MOMENTA = (0.0, 0.9)
HIDDEN = 256
LR = 0.01
BATCH = 64
TARGET = 0.97
COLOURS = {0.0: "#1f77b4", 0.9: "#ff7f0e"}


def parse_idx(raw: bytes) -> np.ndarray:
    """Decode an IDX file (MNIST's format) holding unsigned bytes."""
    if len(raw) < 4 or raw[0] != 0 or raw[1] != 0:
        raise ValueError("not an IDX file: bad magic number")
    if raw[2] != 0x08:
        raise ValueError(f"unsupported IDX type code {raw[2]:#04x}; expected 0x08 (uint8)")
    ndim = raw[3]
    header = 4 + 4 * ndim
    if len(raw) < header:
        raise ValueError("IDX header is truncated")
    shape = struct.unpack(f">{ndim}I", raw[4:header])
    data = np.frombuffer(raw, dtype=np.uint8, offset=header)
    if data.size != int(np.prod(shape)):
        raise ValueError(f"IDX payload has {data.size} bytes, shape {shape} needs {np.prod(shape)}")
    return data.reshape(shape)


def _download(url: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".part")
    urllib.request.urlretrieve(url, tmp)
    tmp.replace(path)


def load_mnist(data_dir=Path("data/mnist")):
    """``(X_train, y_train, X_test, y_test)``; X in [0, 1] with 784 columns, y in 0..9."""
    data_dir = Path(data_dir)
    arrays = {}
    for key, name in FILES.items():
        path = data_dir / name
        if not path.exists():
            _download(MIRROR + name, path)
        with gzip.open(path, "rb") as f:
            arrays[key] = parse_idx(f.read())
    X_train = arrays["X_train"].reshape(len(arrays["X_train"]), -1) / 255.0
    X_test = arrays["X_test"].reshape(len(arrays["X_test"]), -1) / 255.0
    return X_train, arrays["y_train"].astype(int), X_test, arrays["y_test"].astype(int)


def _train(X, y, X_test, y_test, **kwargs):
    model = MLPClassifier(lr=LR, batch_size=BATCH, **kwargs).fit(X, y)
    return model, model.score(X_test, y_test)


def momentum_runs(X, y, X_test, y_test, epochs=15, seed=0, hidden=HIDDEN) -> dict:
    """Same network, same lr and minibatch order, momentum 0 and 0.9."""
    out = {}
    for mom in MOMENTA:
        model, acc = _train(X, y, X_test, y_test, hidden_sizes=(hidden,), momentum=mom,
                            n_epochs=epochs, seed=seed)
        out[mom] = {"loss_curve": model.loss_curve_, "test_accuracy": acc}
    return out


def width_sweep(X, y, X_test, y_test, widths=WIDTHS, epochs=15, seed=0) -> dict:
    """Test accuracy of one-hidden-layer networks of each width, momentum 0.9."""
    acc = [_train(X, y, X_test, y_test, hidden_sizes=(int(m),), momentum=0.9,
                  n_epochs=epochs, seed=seed)[1] for m in widths]
    return {"widths": np.array(widths, dtype=int), "test_accuracy": np.array(acc)}


def plot(momentum: dict, widths: dict, out) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.2))
    for mom, run in momentum.items():
        curve = run["loss_curve"]
        ax1.plot(np.arange(len(curve)), curve, marker="o", ms=3,
                 color=COLOURS.get(mom), label=f"momentum {mom:g}: test accuracy "
                 f"{100 * run['test_accuracy']:.2f}%")
    ax1.set_yscale("log")
    ax1.set_xlabel("epoch")
    ax1.set_ylabel("training loss (mean cross-entropy)")
    ax1.set_title(f"(a) SGD with and without momentum, lr = {LR}")
    ax1.legend(frameon=False)

    w, acc = widths["widths"], widths["test_accuracy"]
    ax2.plot(w, 100 * acc, marker="o", color=COLOURS[0.9])
    for x, a in zip(w, acc):
        ax2.annotate(f"{100 * a:.2f}", (x, 100 * a), textcoords="offset points",
                     xytext=(0, 6), ha="center", fontsize=8)
    ax2.axhline(100 * TARGET, ls="--", color="grey", lw=1, label="97% target")
    ax2.set_xscale("log", base=2)
    ax2.set_xticks(w, [str(int(x)) for x in w])
    ax2.set_xlabel("hidden units")
    ax2.set_ylabel("test accuracy (%)")
    ax2.set_title("(b) One hidden layer, momentum 0.9")
    ax2.legend(frameon=False, loc="lower right")

    fig.suptitle("Two-layer MLP on MNIST (60k train, 10k test), NumPy backprop")
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(Path(__file__).with_suffix(".png")))
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--data-dir", default="data/mnist")
    args = parser.parse_args(argv)

    X, y, X_test, y_test = load_mnist(args.data_dir)
    momentum = momentum_runs(X, y, X_test, y_test, epochs=args.epochs, seed=args.seed)
    for mom, run in momentum.items():
        print(f"momentum {mom:g}: final loss {run['loss_curve'][-1]:.4f}, "
              f"test accuracy {run['test_accuracy']:.4f}")
    widths = width_sweep(X, y, X_test, y_test, epochs=args.epochs, seed=args.seed)
    for m, a in zip(widths["widths"], widths["test_accuracy"]):
        print(f"width {m:4d}: test accuracy {a:.4f}")
    plot(momentum, widths, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
