"""Module 4 figure: the RBF-kernel SVM's boundary, margins and support vectors over gamma and C.

A noisy disc (class 0) inside a noisy ring (class 1), 5% of labels flipped.
Rows vary the kernel width gamma (K(x, z) = exp(-gamma ||x - z||^2), notes 5.4);
columns vary the soft-margin penalty C (notes 6.7). Each panel shows the
decision regions, the boundary f(x) = 0 (solid), the margins f(x) = +-1
(dashed) and the support vectors (ringed), with the number of support vectors
and the test error in the title.

    python experiments/svm_decision_boundary.py [--out PATH] [--seed N]

Design: ``design/experiments/svm_decision_boundary.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mlfs.svm.smo import SVC

GAMMAS = (0.1, 1.0, 10.0)
CS = (0.1, 1.0, 100.0)
N_TRAIN, N_TEST = 200, 5000


def ring_data(n, noise=0.25, flip=0.05, rng=None):
    """``n`` points: radius U(0, 1) for class 0, U(1.5, 2.5) for class 1, plus noise and flips."""
    rng = np.random.default_rng(0) if rng is None else rng
    y = np.arange(n) % 2
    radius = np.where(y == 0, rng.uniform(0.0, 1.0, n), rng.uniform(1.5, 2.5, n))
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    X += noise * rng.normal(size=X.shape)
    flipped = rng.random(n) < flip
    y = np.where(flipped, 1 - y, y)
    return X, y


def _error(model, X, y) -> float:
    return 1.0 - model.score(X, y)


def fit_grid(X, y, X_test, y_test, gammas=GAMMAS, Cs=CS):
    """Fit ``SVC(kernel="rbf", gamma, C)`` for every pair, gamma outer and C inner."""
    results = []
    for gamma in gammas:
        for C in Cs:
            model = SVC(C=C, kernel="rbf", gamma=gamma).fit(X, y)
            results.append({
                "gamma": gamma, "C": C, "model": model,
                "n_sv": len(model.support_),
                "train_error": _error(model, X, y),
                "test_error": _error(model, X_test, y_test),
            })
    return results


def plot(results, X, y, path) -> None:
    """A gammas-by-Cs grid of decision-boundary panels, saved as a PNG."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap

    gammas = sorted({r["gamma"] for r in results})
    Cs = sorted({r["C"] for r in results})
    lim = np.abs(X).max() * 1.05
    grid = np.linspace(-lim, lim, 200)
    G0, G1 = np.meshgrid(grid, grid)
    points = np.column_stack([G0.ravel(), G1.ravel()])
    colours = ("#1f77b4", "#ff7f0e")

    fig, axes = plt.subplots(len(gammas), len(Cs), figsize=(3.6 * len(Cs), 3.6 * len(gammas)),
                             squeeze=False, sharex=True, sharey=True)
    for r in results:
        ax = axes[gammas.index(r["gamma"]), Cs.index(r["C"])]
        f = r["model"].decision_function(points).reshape(G0.shape)
        ax.contourf(G0, G1, f > 0, levels=[-0.5, 0.5, 1.5], alpha=0.15,
                    cmap=ListedColormap(colours))
        ax.contour(G0, G1, f, levels=[-1, 0, 1], colors="k",
                   linestyles=["--", "-", "--"], linewidths=[0.8, 1.4, 0.8])
        for k in (0, 1):
            ax.scatter(*X[y == k].T, s=9, color=colours[k], label=f"class {k}")
        sv = r["model"].support_vectors_
        ax.scatter(*sv.T, s=40, facecolors="none", edgecolors="k", linewidths=0.6,
                   label="support vector")
        ax.set_title(f"γ = {r['gamma']:g}, C = {r['C']:g}\n"
                     f"{r['n_sv']} SVs, test error {r['test_error']:.3f}", fontsize=9)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_aspect("equal")
        ax.tick_params(labelsize=7)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.suptitle("RBF-kernel SVM (SMO): rows vary γ, columns vary C; "
                 "solid f(x) = 0, dashed f(x) = ±1", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path(__file__).with_suffix(".png"))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    rng = np.random.default_rng(args.seed)
    X, y = ring_data(N_TRAIN, rng=rng)
    X_test, y_test = ring_data(N_TEST, rng=rng)
    results = fit_grid(X, y, X_test, y_test)
    print(f"{'gamma':>6} {'C':>6} {'n_SV':>5} {'train':>6} {'test':>6}")
    for r in results:
        print(f"{r['gamma']:6g} {r['C']:6g} {r['n_sv']:5d} "
              f"{r['train_error']:6.3f} {r['test_error']:6.3f}")
    plot(results, X, y, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
