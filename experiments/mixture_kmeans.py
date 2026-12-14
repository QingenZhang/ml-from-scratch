"""Module 8 figure (k-means): coordinate descent on J and its local optima (notes ch. 10).

Nine 2-d Gaussian blobs on a 3 x 3 grid, clustered with k = 9 from many starts:
the notes' start (k random training examples) against k-means++ seeding.

(a) one run from a random start that ends in a local optimum, with each
    centroid's path; (b) J against iteration for every run (never increases);
(c) the final J of every run, per start, with the best J found dashed.

    python experiments/mixture_kmeans.py [--out PATH] [--runs N] [--seed N]

Design: ``design/experiments/mixture_kmeans.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mlfs.mixture.base import init_centroids
from mlfs.mixture.kmeans import LloydResult, lloyd

INITS = ("random", "k-means++")
COLOURS = dict(zip(INITS, ("#ff7f0e", "#1f77b4")))
K = 9
NEAR_BEST = 1e-3  # a run "finds the best" if its J is within 0.1% of the best J


def blob_grid(n_per: int = 60, side: int = 3, spacing: float = 4.0, std: float = 0.6,
              rng=None) -> tuple[np.ndarray, np.ndarray]:
    """``side**2`` isotropic Gaussian blobs on a square grid; returns X and the blob index."""
    rng = np.random.default_rng(0) if rng is None else rng
    g = spacing * np.arange(side)
    centres = np.array([(a, b) for a in g for b in g])
    y = np.repeat(np.arange(side * side), n_per)
    return centres[y] + std * rng.normal(size=(len(y), 2)), y


def run_many(X, k: int, init: str, n_runs: int = 100, seed: int = 0) -> list[LloydResult]:
    """``n_runs`` runs of Lloyd's algorithm to a fixed point, from starts drawn by ``init``."""
    rng = np.random.default_rng(seed)
    return [lloyd(X, init_centroids(X, k, init, rng), tol=0.0) for _ in range(n_runs)]


def _summary(runs, best: float) -> dict:
    J = np.array([r.inertia for r in runs])
    return {"found": float(np.mean(J <= best * (1 + NEAR_BEST))),
            "median_iter": float(np.median([r.n_iter for r in runs])),
            "worst": float(J.max())}


def _best(runs: dict) -> float:
    return min(r.inertia for rs in runs.values() for r in rs)


def plot(X, runs: dict, path, traced: LloydResult | None = None) -> None:
    """Three panels: a traced run, J per iteration, final J per run."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    best = _best(runs)
    if traced is None:
        stuck = [r for r in runs["random"] if r.inertia > best * 1.01]
        traced = stuck[0] if stuck else runs["random"][0]

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(15, 4.6))

    cmap = plt.get_cmap("tab10")
    ax_a.scatter(X[:, 0], X[:, 1], c=[cmap(c % 10) for c in traced.labels], s=8, alpha=0.6)
    for j in range(traced.centers.shape[0]):
        path_j = traced.center_path[:, j]
        ax_a.plot(path_j[:, 0], path_j[:, 1], "-", color="k", lw=1)
        ax_a.plot(*path_j[0], "o", mfc="none", mec="k", ms=7)
        ax_a.plot(*path_j[-1], "x", color="k", ms=9, mew=2)
    ax_a.set_title(f"(a) one random start, {traced.n_iter} iterations, J = {traced.inertia:.0f}\n"
                   f"(best J found {best:.0f}; o start, x end)", fontsize=10)
    ax_a.set_aspect("equal")
    ax_a.set_xticks([])
    ax_a.set_yticks([])

    for name in INITS:
        for i, r in enumerate(runs[name]):
            ax_b.plot(np.arange(r.n_iter + 1), r.history, color=COLOURS[name], lw=0.7, alpha=0.4,
                      label=name if i == 0 else None)
    ax_b.axhline(best, color="0.3", ls="--", lw=1, label="best J found")
    ax_b.set_yscale("log")
    ax_b.set_xlabel("iteration t")
    ax_b.set_ylabel("distortion J(c, μ)")
    ax_b.set_title("(b) J never increases (coordinate descent)", fontsize=10)
    ax_b.grid(alpha=0.3, which="both")
    ax_b.legend(fontsize=8)

    rng = np.random.default_rng(0)
    labels = []
    for x, name in enumerate(INITS):
        J = np.array([r.inertia for r in runs[name]])
        s = _summary(runs[name], best)
        ax_c.scatter(x + 0.15 * rng.uniform(-1, 1, len(J)), J, s=12, alpha=0.6,
                     color=COLOURS[name])
        labels.append(f"{name} start\n{100 * s['found']:.0f}% find the best")
    ax_c.axhline(best, color="0.3", ls="--", lw=1)
    ax_c.set_xticks(range(len(INITS)), labels)
    ax_c.set_xlim(-0.6, len(INITS) - 0.4)
    ax_c.set_ylabel("final J")
    ax_c.set_title(f"(c) local optima: final J of each of {len(runs[INITS[0]])} runs",
                   fontsize=10)
    ax_c.grid(alpha=0.3, axis="y")

    fig.suptitle("k-means on nine blobs, k = 9 (notes ch. 10)", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".png"))
    parser.add_argument("--runs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    X, _ = blob_grid(rng=np.random.default_rng(args.seed))
    runs = {name: run_many(X, K, name, args.runs, args.seed) for name in INITS}
    best = _best(runs)
    print(f"best J found {best:.2f}")
    for name in INITS:
        s = _summary(runs[name], best)
        print(f"  {name:10s} find best {100 * s['found']:5.1f}%   median iterations "
              f"{s['median_iter']:4.1f}   worst J {s['worst']:.1f}")
    plot(X, runs, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
