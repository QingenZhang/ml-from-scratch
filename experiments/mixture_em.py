"""Module 8 figure (EM): a mixture of Gaussians fitted by EM, against k-means (notes ch. 11).

Three 2-d Gaussians, two long and thin crossing at an angle and one round.
(a) EM's start and (b) its converged fit, as 1- and 2-sd ellipses over points
coloured by their responsibilities; (c) k-means on the same data; (d) the
log-likelihood per iteration for 20 starts (never decreases), with the true
parameters' value dashed.

    python experiments/mixture_em.py [--out PATH] [--runs N] [--seed N]

Design: ``design/experiments/mixture_em.md``.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np

from mlfs.mixture.gmm import EMResult, e_step, em, init_params
from mlfs.mixture.kmeans import KMeans

TRUE = {
    "weights": np.array([0.5, 0.3, 0.2]),
    "means": np.array([[0.0, 0.0], [1.0, 3.0], [5.0, 0.5]]),
    "covariances": np.array([[[6.0, 2.2], [2.2, 1.0]],
                             [[0.6, -0.9], [-0.9, 3.0]],
                             [[1.0, 0.0], [0.0, 1.0]]]),
}
K = 3
COLOURS = np.array([[0.12, 0.47, 0.71], [1.0, 0.5, 0.05], [0.17, 0.63, 0.17]])


def sample_mixture(n: int, weights, means, covariances, rng=None):
    """``z ~ Multinomial(weights)``, ``x | z = j ~ N(means[j], covariances[j])``; returns X, z."""
    rng = np.random.default_rng(0) if rng is None else rng
    means = np.asarray(means, dtype=float)
    z = rng.choice(len(weights), size=n, p=weights)
    L = np.linalg.cholesky(np.asarray(covariances, dtype=float))
    X = means[z] + np.einsum("nij,nj->ni", L[z], rng.normal(size=(n, means.shape[1])))
    return X, z


def agreement(labels, truth, k: int) -> float:
    """Fraction of points whose cluster equals the true component, under the best relabelling."""
    labels, truth = np.asarray(labels), np.asarray(truth)
    return max(float(np.mean(np.asarray(perm)[labels] == truth))
               for perm in itertools.permutations(range(k)))


def run_em(X, k: int, n_runs: int = 20, seed: int = 0, tol: float = 1e-6) -> list[EMResult]:
    """EM from ``n_runs`` k-means++ starts (as ``GaussianMixture`` builds them)."""
    rng = np.random.default_rng(seed)
    return [em(X, *init_params(X, k, "k-means++", rng), max_iter=1000, tol=tol)
            for _ in range(n_runs)]


def _ellipse(ax, mean, cov, colour, ls="-") -> None:
    from matplotlib.patches import Ellipse

    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, -1], vecs[0, -1]))
    for r in (1, 2):
        ax.add_patch(Ellipse(mean, 2 * r * np.sqrt(vals[-1]), 2 * r * np.sqrt(vals[0]),
                             angle=angle, fill=False, color=colour, lw=1.6 / r, ls=ls))


def _soft_colours(resp) -> np.ndarray:
    return np.clip(np.asarray(resp) @ COLOURS, 0, 1)


def plot(X, z, runs, kmeans_labels, path) -> None:
    """2 x 2: EM start, EM converged, k-means, log-likelihood per iteration."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = max(runs, key=lambda r: r.log_likelihood)
    true_ll = e_step(X, TRUE["weights"], TRUE["means"], TRUE["covariances"])[1]
    fig, axes = plt.subplots(2, 2, figsize=(11, 9.5))
    lims = (X[:, 0].min() - 1, X[:, 0].max() + 1), (X[:, 1].min() - 1, X[:, 1].max() + 1)

    def scatter_panel(ax, title, colours, means, covs):
        ax.scatter(X[:, 0], X[:, 1], c=colours, s=7, alpha=0.7, lw=0)
        for j in range(len(means)):
            _ellipse(ax, means[j], covs[j], "k")
        ax.plot(*TRUE["means"].T, "+", color="0.5", ms=12, mew=1.5)
        ax.set_xlim(*lims[0])
        ax.set_ylim(*lims[1])
        ax.set_aspect("equal")
        ax.set_title(title, fontsize=10)

    w0, m0, c0 = best.weights_path[0], best.means_path[0], best.covariances_path[0]
    resp0 = np.exp(e_step(X, w0, m0, c0)[0])
    scatter_panel(axes[0, 0], f"(a) EM start (k-means++ means, one M-step)\n"
                  f"ℓ/n = {best.history[0]:.3f}", _soft_colours(resp0), m0, c0)
    acc = agreement(best.resp.argmax(axis=1), z, K)
    scatter_panel(axes[0, 1], f"(b) EM converged, {best.n_iter} iterations, "
                  f"ℓ/n = {best.log_likelihood:.3f}\ncolour = responsibilities; "
                  f"{100 * acc:.1f}% match the true component",
                  _soft_colours(best.resp), best.means, best.covariances)

    ax = axes[1, 0]
    km_acc = agreement(kmeans_labels, z, K)
    ax.scatter(X[:, 0], X[:, 1], c=COLOURS[kmeans_labels], s=7, alpha=0.7, lw=0)
    for j in range(K):
        ax.plot(*X[kmeans_labels == j].mean(axis=0), "x", color="k", ms=10, mew=2)
    ax.plot(*TRUE["means"].T, "+", color="0.5", ms=12, mew=1.5)
    ax.set_xlim(*lims[0])
    ax.set_ylim(*lims[1])
    ax.set_aspect("equal")
    ax.set_title(f"(c) k-means, k = 3: hard, spherical clusters\n"
                 f"{100 * km_acc:.1f}% match the true component", fontsize=10)

    ax = axes[1, 1]
    for r in runs:
        ax.plot(np.arange(r.n_iter + 1), r.history, color="#1f77b4", lw=0.8, alpha=0.5)
    ax.axhline(true_ll, color="0.3", ls="--", lw=1, label=f"true parameters ({true_ll:.3f})")
    ax.set_xlabel("iteration t (M-steps)")
    ax.set_ylabel("ℓ(θ) / n after t M-steps")
    ax.set_title(f"(d) ℓ never decreases: {len(runs)} EM runs", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8, loc="lower right")

    fig.suptitle("Mixture of Gaussians by EM (notes 11.1, 11.4)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".png"))
    parser.add_argument("--runs", type=int, default=20)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    X, z = sample_mixture(600, **TRUE, rng=np.random.default_rng(args.seed))
    runs = run_em(X, K, args.runs, args.seed)
    km = KMeans(K, n_init=10, seed=args.seed).fit(X)
    true_ll = e_step(X, TRUE["weights"], TRUE["means"], TRUE["covariances"])[1]
    best = max(runs, key=lambda r: r.log_likelihood)
    finals = np.array([r.log_likelihood for r in runs])
    print(f"true parameters l/n {true_ll:.4f}; best EM l/n {best.log_likelihood:.4f}")
    print(f"EM runs: iterations median {np.median([r.n_iter for r in runs]):.0f}, "
          f"max {max(r.n_iter for r in runs)}; final l/n from {finals.min():.4f} "
          f"to {finals.max():.4f}")
    print(f"agreement with the true components: EM {agreement(best.resp.argmax(1), z, K):.3f}, "
          f"k-means {agreement(km.labels_, z, K):.3f}")
    plot(X, z, runs, km.labels_, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
