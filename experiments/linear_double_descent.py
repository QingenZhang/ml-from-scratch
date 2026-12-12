"""Module 1 figure: model-wise double descent for linear regression.

Fix n training points, fit on the first p of D features for a range of p, and
plot test error and coefficient norm against p, for minimum-norm least
squares (alpha = 0) and ridge. Notes 8.2.

    python experiments/linear_double_descent.py [--out PATH] [--trials N]

Design: ``design/experiments/linear_double_descent.md``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mlfs.linear.ols import LinearRegression
from mlfs.linear.ridge import Ridge


def make_problem(rng, n_train=100, n_test=1000, n_features=400, noise=0.5) -> dict:
    """One synthetic problem: Gaussian features; unit-norm coefficients that decay as 1/j.

    The decay gives the classical U at small p: the first features carry most
    of the signal, so adding them helps until variance takes over.
    """
    coef = rng.choice([-1.0, 1.0], size=n_features) / np.arange(1, n_features + 1)
    coef /= np.linalg.norm(coef)
    X_train = rng.normal(size=(n_train, n_features))
    X_test = rng.normal(size=(n_test, n_features))
    y_train = X_train @ coef + noise * rng.normal(size=n_train)
    y_test = X_test @ coef + noise * rng.normal(size=n_test)
    return dict(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test, coef=coef)


def _model(alpha: float):
    if alpha == 0:
        return LinearRegression(solver="svd", fit_intercept=False)
    return Ridge(alpha, solver="svd", fit_intercept=False)


def double_descent_curves(ps, alphas=(0.0, 1.0, 10.0), n_trials=20, seed=0,
                          **problem_kwargs) -> dict:
    """Mean test MSE and coefficient norm, shape (len(alphas), len(ps)), over trials."""
    ps = np.asarray(ps, dtype=int)
    alphas = np.asarray(alphas, dtype=float)
    D = problem_kwargs.get("n_features", 400)
    if ps.max() > D:
        raise ValueError(f"every p must be <= n_features={D}")
    rng = np.random.default_rng(seed)
    mse = np.zeros((len(alphas), len(ps)))
    norm = np.zeros_like(mse)
    for _ in range(n_trials):
        prob = make_problem(rng, **problem_kwargs)
        for k, p in enumerate(ps):
            Xtr, Xte = prob["X_train"][:, :p], prob["X_test"][:, :p]
            for m, alpha in enumerate(alphas):
                model = _model(alpha).fit(Xtr, prob["y_train"])
                mse[m, k] += np.mean((model.predict(Xte) - prob["y_test"]) ** 2)
                norm[m, k] += np.linalg.norm(model.coef_)
    n_train = problem_kwargs.get("n_train", 100)
    return dict(ps=ps, alphas=alphas, test_mse=mse / n_trials,
                coef_norm=norm / n_trials, n_train=n_train)


def plot(curves: dict, path) -> None:
    """Two panels, test MSE and coefficient norm against p, saved to ``path``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for m, alpha in enumerate(curves["alphas"]):
        label = "min-norm least squares" if alpha == 0 else f"ridge, alpha = {alpha:g}"
        axes[0].plot(curves["ps"], curves["test_mse"][m], label=label)
        axes[1].plot(curves["ps"], curves["coef_norm"][m], label=label)
    for ax, ylabel in zip(axes, ["test MSE", "norm of fitted coefficients"]):
        ax.axvline(curves["n_train"], color="grey", linestyle="--", linewidth=1)
        ax.set_yscale("log")
        ax.set_xlabel("number of features p")
        ax.set_ylabel(ylabel)
    axes[0].set_title(f"Model-wise double descent (n = {curves['n_train']})")
    axes[1].set_title("Coefficient norm peaks at p = n")
    axes[0].legend()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(Path(__file__).with_suffix(".png")))
    parser.add_argument("--trials", type=int, default=20)
    args = parser.parse_args(argv)
    ps = np.unique(np.r_[np.arange(5, 80, 5), np.arange(80, 121, 2),
                         np.arange(125, 401, 15), 400])
    curves = double_descent_curves(ps, n_trials=args.trials)
    plot(curves, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
