"""Module 9 figure: PCA against ICA, and which sources the notes' ICA can separate.

(a) PCA's directions (orthogonal, maximum variance) and ICA's mixing
    directions on two mixed Laplace sources (notes ch. 12 and 13);
(b) the cocktail party: three bursty "voices", their mixtures, ICA's
    recovered sources and PCA's whitened components;
(c) separation error (Amari distance) per epoch for Laplace, uniform and
    Gaussian sources, with the notes' sigmoid source density.

    python experiments/decomp_pca_ica.py [--out PATH] [--seed N] [--epochs N]

Design: ``design/experiments/decomp_pca_ica.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mlfs.decomp.base import whitening_matrix
from mlfs.decomp.ica import ICA, _random_orthogonal, amari_distance, sga
from mlfs.decomp.pca import PCA

KINDS = ("laplace", "uniform", "gaussian")
COLOURS = dict(zip(KINDS, ("#1f77b4", "#ff7f0e", "#7f7f7f")))


def mixing_matrix(d: int, rng, cond_max: float = 5.0) -> np.ndarray:
    """A random Gaussian ``(d, d)`` matrix with condition number at most ``cond_max``."""
    while True:
        A = rng.normal(size=(d, d))
        if np.linalg.cond(A) <= cond_max:
            return A


def iid_sources(kind: str, n: int, d: int, rng) -> np.ndarray:
    """``(n, d)`` independent zero-mean, unit-variance draws from ``kind``."""
    if kind == "laplace":
        return rng.laplace(scale=1 / np.sqrt(2), size=(n, d))
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), size=(n, d))
    if kind == "gaussian":
        return rng.normal(size=(n, d))
    raise ValueError(f"kind must be one of {KINDS}, got {kind!r}")


def voices(n: int = 4000, rng=None) -> tuple[np.ndarray, np.ndarray]:
    """Three tones under random on/off envelopes, unit variance: heavy-tailed like speech."""
    rng = np.random.default_rng(0) if rng is None else rng
    t = np.arange(n) / n
    S = np.empty((n, 3))
    for j, freq in enumerate((23.0, 57.0, 101.0)):
        envelope = np.empty(n)
        i = 0
        while i < n:
            length = int(rng.integers(n // 40, n // 8))
            envelope[i:i + length] = float(rng.uniform() < 0.4)
            i += length
        tone = np.sin(2 * np.pi * freq * t + rng.uniform(0, 2 * np.pi))
        S[:, j] = envelope * tone + 0.02 * rng.normal(size=n)
    S -= S.mean(axis=0)
    return S / S.std(axis=0), t


def match(S, S_hat) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Pair true and recovered sources by largest |corr|, greedily.

    Returns the permutation, the signed correlations of the pairs and the |corr| matrix.

    ``S_hat[:, perm[j]]`` is the recovered source paired with ``S[:, j]``.
    """
    d = S.shape[1]
    C = np.corrcoef(S.T, S_hat.T)[:d, d:]
    absC = np.abs(C)
    work = absC.copy()
    perm = np.empty(d, dtype=int)
    for _ in range(d):
        i, j = np.unravel_index(np.argmax(work), work.shape)
        perm[i] = j
        work[i, :] = -1
        work[:, j] = -1
    return perm, C[np.arange(d), perm], absC


def separation_curves(n: int = 2000, d: int = 3, seed: int = 0, epochs: int = 60,
                      batch_size: int = 10) -> dict:
    """Amari distance of ``W_t K A`` after each epoch of the notes' rule, per source kind."""
    rng = np.random.default_rng(seed)
    A = mixing_matrix(d, rng)
    W0 = _random_orthogonal(d, rng)
    curves = {}
    for kind in KINDS:
        X = iid_sources(kind, n, d, rng) @ A.T
        Xc = X - X.mean(axis=0)
        K = whitening_matrix(Xc)
        run = sga(Xc @ K.T, W0, max_iter=epochs, batch_size=batch_size, tol=0.0, rng=seed)
        curves[kind] = np.array([amari_distance(W @ K @ A) for W in run.W_path])
    return curves


def _arrow(ax, v, **kw):
    ax.annotate("", xy=v, xytext=(0, 0), arrowprops=dict(arrowstyle="-|>", lw=2, **kw))


def plot(path, seed: int = 0, epochs: int = 60) -> None:
    """Draw the three panels and save the figure to ``path``."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(seed)
    fig = plt.figure(figsize=(16, 5.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.5, 1])
    ax_a, ax_b, ax_c = (fig.add_subplot(grid[0, i]) for i in range(3))

    # (a) directions on 2-d data
    A2 = np.array([[1.0, 0.9], [0.15, 1.0]]) * np.array([2.0, 1.0])
    S2 = iid_sources("laplace", 1500, 2, rng)
    X2 = S2 @ A2.T
    X2 -= X2.mean(axis=0)
    pca2 = PCA().fit(X2)
    ica2 = ICA(seed=seed, batch_size=10).fit(X2)
    ax_a.scatter(X2[:, 0], X2[:, 1], s=4, alpha=0.25, color="0.4")
    for j, (u, lam) in enumerate(zip(pca2.components_, pca2.explained_variance_)):
        _arrow(ax_a, 2.5 * np.sqrt(lam) * u, color="#ff7f0e")
    lim = 1.3 * np.quantile(np.abs(X2), 0.995)
    for j in range(2):
        a_true = A2[:, j] / np.linalg.norm(A2[:, j])
        ax_a.plot(*(np.outer([-lim, lim], a_true).T), "k--", lw=1)
        a_hat = ica2.mixing_[:, j] / np.linalg.norm(ica2.mixing_[:, j])
        cos = (A2 / np.linalg.norm(A2, axis=0)).T @ a_hat  # point it along its true column
        a_hat *= np.sign(cos[np.argmax(np.abs(cos))])
        _arrow(ax_a, 0.6 * lim * a_hat, color="#1f77b4")
    ax_a.plot([], [], color="#ff7f0e", lw=2, label="PCA: u₁, u₂ (length ∝ √λ)")
    ax_a.plot([], [], color="#1f77b4", lw=2, label="ICA: columns of A = W⁻¹")
    ax_a.plot([], [], "k--", lw=1, label="true mixing directions")
    ax_a.set_xlim(-lim, lim)
    ax_a.set_ylim(-lim, lim)
    ax_a.set_aspect("equal")
    ax_a.legend(fontsize=8, loc="lower right")
    ax_a.set_title("(a) two Laplace sources, x = As:\nPCA's axes are orthogonal, ICA's follow A",
                   fontsize=10)

    # (b) the cocktail party
    S, t = voices(rng=rng)
    A = mixing_matrix(3, rng)
    X = S @ A.T
    S_ica = ICA(seed=seed, batch_size=10).fit_transform(X)
    S_pca = PCA(whiten=True).fit_transform(X)
    window = slice(0, 1200)
    groups = [("sources s", S, None), ("microphones x = As", X / X.std(axis=0), None),
              ("ICA: Wx", S_ica, "#1f77b4"), ("PCA (whitened)", S_pca, "#ff7f0e")]
    offset, yticks, ylabels = 0.0, [], []
    for name, sig, colour in groups:
        if colour is None:
            shown, labels = sig, ["", "", ""]
        else:
            perm, signed, _ = match(S, sig)
            shown = sig[:, perm] * np.sign(signed)
            shown = shown / shown.std(axis=0)
            labels = [f"|corr| {abs(c):.2f}" for c in signed]
        for j in range(3):
            ax_b.plot(t[window], shown[window, j] - offset, lw=0.6, color=colour or "k")
            if labels[j]:
                ax_b.text(t[window][-1] * 1.01, -offset, labels[j], ha="left", va="center",
                          fontsize=7, color=colour)
            offset += 4.0
        yticks.append(-offset + 8.0)
        ylabels.append(name)
        offset += 2.0
    ax_b.set_yticks(yticks, ylabels, fontsize=9)
    ax_b.set_xlim(0, t[window][-1] * 1.12)
    ax_b.set_xlabel("time")
    ax_b.set_title("(b) the cocktail party: 3 voices, 3 microphones\n"
                   "(recovered sources matched to the true ones; order, sign and scale are free)",
                   fontsize=10)

    # (c) separation per epoch
    curves = separation_curves(seed=seed, epochs=epochs)
    for kind in KINDS:
        ax_c.plot(np.arange(len(curves[kind])), curves[kind], color=COLOURS[kind], lw=2,
                  label=f"{kind} sources")
    ax_c.set_ylim(0, None)
    ax_c.set_xlabel("epoch")
    ax_c.set_ylabel("Amari distance of W K A (0 = separated)")
    ax_c.set_title("(c) the sigmoid density separates heavy-tailed\n"
                   "sources only (3 sources, same A, same start)", fontsize=10)
    ax_c.grid(alpha=0.3)
    ax_c.legend(fontsize=8)

    fig.suptitle("PCA and ICA (notes ch. 12 and 13)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".png"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=60)
    args = parser.parse_args(argv)
    plot(args.out, seed=args.seed, epochs=args.epochs)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
