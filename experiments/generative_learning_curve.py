"""Module 3 figure: learning curves of GDA (LDA) against logistic regression (notes 4.1.3).

Three problems on which p(y | x) is exactly logistic, so logistic regression is
always correctly specified:

1. x | y Gaussian with a shared covariance: the GDA model, so GDA is correct too.
2. x_j | y ~ Poisson(lambda_{y,j}), the notes' own example: GDA is misspecified.
3. x_j | y ~ Exponential(rate lambda_{y,j}), skewed with class-dependent variance:
   GDA is misspecified badly enough to stay above the Bayes error.

Each curve is the mean test error over repeated training sets, with a band of
one standard error; the dashed line is the Bayes error.

    python experiments/generative_learning_curve.py [--out PATH] [--reps N] [--seed N]

Design: ``design/experiments/generative_learning_curve.md``.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np

from mlfs.generative.gda import LDA
from mlfs.glm.logistic import LogisticRegression

MODELS = ("GDA (LDA)", "logistic regression")
COLOURS = dict(zip(MODELS, ("#1f77b4", "#ff7f0e")))
SIZES = (15, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000)
LOGISTIC_ALPHA = 1e-3  # only so a separable small sample has a finite optimum


@dataclass(frozen=True)
class Problem:
    """A binary problem with known truth: a sampler and the true log-odds."""

    name: str
    p: int
    sample: Callable[[int, np.random.Generator], tuple[np.ndarray, np.ndarray]]
    log_odds: Callable[[np.ndarray], np.ndarray]
    truth: dict = field(default_factory=dict)  # the generating parameters, for tests


def gaussian_problem(p: int = 10, seed: int = 0) -> Problem:
    """x | y = k ~ N(mu_k, Sigma), shared Sigma, Mahalanobis distance 2.5 between means."""
    rng = np.random.default_rng(seed)
    A = rng.normal(size=(p, p))
    cov = A @ A.T / p + 0.5 * np.eye(p)
    L = np.linalg.cholesky(cov)
    u = rng.normal(size=p)
    u *= 2.5 / np.sqrt(u @ np.linalg.solve(cov, u))  # Mahalanobis length 2.5
    means = np.stack([-u / 2, u / 2])
    theta = np.linalg.solve(cov, means[1] - means[0])
    theta0 = -0.5 * (means[1] @ np.linalg.solve(cov, means[1])
                     - means[0] @ np.linalg.solve(cov, means[0]))

    def sample(n, rng):
        y = rng.integers(0, 2, n)
        return means[y] + rng.normal(size=(n, p)) @ L.T, y

    return Problem("Gaussian classes, shared covariance (GDA holds)", p, sample,
                   lambda X: X @ theta + theta0, {"means": means, "cov": cov})


def poisson_problem(p: int = 10, seed: int = 0) -> Problem:
    """x_j | y = k ~ Poisson(lambda_kj) independently: logistic p(y|x), non-Gaussian x."""
    rng = np.random.default_rng(seed)
    lam0 = rng.uniform(1.0, 4.0, size=p)
    lam1 = lam0 * rng.uniform(0.6, 1.6, size=p)
    rates = np.stack([lam0, lam1])
    theta = np.log(lam1 / lam0)
    theta0 = -np.sum(lam1 - lam0)

    def sample(n, rng):
        y = rng.integers(0, 2, n)
        return rng.poisson(rates[y]).astype(float), y

    return Problem("Poisson counts (the notes' example)", p, sample,
                   lambda X: X @ theta + theta0, {"rates": rates})


def exponential_problem(p: int = 10, seed: int = 0) -> Problem:
    """x_j | y = k ~ Exponential(rate lambda_kj): logistic p(y|x), skewed x.

    Class 0 has every rate 1; class 1 multiplies them by 1.5, 8, 1/1.5, 1/8 in
    turn, so some features are weak and some strong, and the class variances
    ``1/lambda^2`` differ by up to 64 times. ``seed`` is unused (the problem is
    fixed) and kept for a uniform signature.
    """
    ratios = np.resize([1.5, 8.0, 1 / 1.5, 1 / 8.0], p)
    rates = np.stack([np.ones(p), ratios])
    theta = rates[0] - rates[1]  # log-odds: sum_j (lambda_0j - lambda_1j) x_j + log(lambda_1j / lambda_0j)
    theta0 = np.sum(np.log(rates[1] / rates[0]))

    def sample(n, rng):
        y = rng.integers(0, 2, n)
        return rng.exponential(1.0 / rates[y]), y

    return Problem("Exponential features (GDA misspecified)", p, sample,
                   lambda X: X @ theta + theta0, {"rates": rates})


PROBLEMS = (gaussian_problem, poisson_problem, exponential_problem)


def _error(model, X, y) -> float:
    return 1.0 - model.score(X, y)


def _fit_both(X, y):
    return (LDA().fit(X, y),
            LogisticRegression(alpha=LOGISTIC_ALPHA).fit(X, y))


def learning_curve(problem: Problem, sizes=SIZES, n_reps: int = 100,
                   n_test: int = 20_000, seed: int = 0) -> dict:
    """Mean and standard error of each model's test error at each training size."""
    sizes = np.asarray(sizes, dtype=int)
    if np.any(sizes <= problem.p + 2):
        raise ValueError(f"every size must exceed p + 2 = {problem.p + 2}, got {sizes.min()}")
    rng = np.random.default_rng(seed)
    X_test, y_test = problem.sample(n_test, rng)
    bayes = float(np.mean((problem.log_odds(X_test) > 0) != y_test))
    errors = {label: np.empty((len(sizes), n_reps)) for label in MODELS}
    for s, n in enumerate(sizes):
        for r in range(n_reps):
            X, y = problem.sample(n, rng)
            while len(np.unique(y)) < 2:
                X, y = problem.sample(n, rng)
            for label, model in zip(MODELS, _fit_both(X, y)):
                errors[label][s, r] = _error(model, X_test, y_test)
    out = {"sizes": sizes, "bayes": bayes}
    for label, e in errors.items():
        out[label] = {"mean": e.mean(axis=1), "se": e.std(axis=1, ddof=1) / np.sqrt(n_reps)}
    return out


def plot(curves: dict, path) -> None:
    """One panel per problem: test error against training size, Bayes error dashed."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    fig, axes = plt.subplots(1, len(curves), figsize=(4.8 * len(curves), 4.2), squeeze=False)
    for ax, (name, c) in zip(axes[0], curves.items()):
        for label in MODELS:
            mean, se = c[label]["mean"], c[label]["se"]
            ax.plot(c["sizes"], mean, "o-", ms=3.5, color=COLOURS[label], label=label)
            ax.fill_between(c["sizes"], mean - se, mean + se, color=COLOURS[label], alpha=0.2)
        ax.axhline(c["bayes"], color="0.4", ls="--", lw=1, label="Bayes error")
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=0))
        ax.yaxis.set_minor_formatter(PercentFormatter(1.0, decimals=0))
        ax.set_xlabel("training examples n")
        ax.set_ylabel("test error")
        ax.set_title(name, fontsize=10)
        ax.grid(alpha=0.3, which="both")
        ax.legend(fontsize=8)
    fig.suptitle("Generative (GDA) against discriminative (logistic regression), notes 4.1.3",
                 fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    default = Path(__file__).with_suffix(".png")
    parser.add_argument("--out", type=Path, default=default)
    parser.add_argument("--reps", type=int, default=100)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    curves = {}
    for make in PROBLEMS:
        problem = make(seed=args.seed)
        curves[problem.name] = c = learning_curve(problem, n_reps=args.reps, seed=args.seed)
        print(problem.name, f"Bayes error {c['bayes']:.3f}")
        for label in MODELS:
            print(f"  {label:20s}", " ".join(f"{e:.3f}" for e in c[label]["mean"]))
    plot(curves, args.out)
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
