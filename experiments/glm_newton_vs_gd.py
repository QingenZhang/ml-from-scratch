"""Module 2 figure: gradient descent against Newton's method (IRLS) for logistic regression.

Left: suboptimality J(theta_k) - J* against iteration on one problem (kappa = 100).
Right: iterations (solid) and loss evaluations (dashed) needed to reach
J - J* < 1e-8, against the condition number kappa of the feature covariance.

    python experiments/glm_newton_vs_gd.py [--out PATH] [--seed N]

Design: ``design/experiments/glm_newton_vs_gd.md``.
"""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

import numpy as np

from mlfs.core.numerics import sigmoid
from mlfs.core.optim import GradientDescent, Newton, Objective
from mlfs.core.validation import add_intercept
from mlfs.glm.base import nll_objective
from mlfs.glm.logistic import Bernoulli, LogisticRegression

SOLVERS = ("GD, fixed step 1/L", "GD, line search from 10/L", "Newton (IRLS)")
COLOURS = dict(zip(SOLVERS, ("#1f77b4", "#ff7f0e", "#2ca02c")))
FLOOR = 1e-16


def make_problem(kappa, n=1000, p=10, seed=0):
    """Binary data whose feature covariance has condition number about ``kappa``."""
    if kappa < 1:
        raise ValueError(f"kappa must be >= 1, got {kappa}")
    rng = np.random.default_rng(seed)
    scales = np.logspace(0, -0.5 * np.log10(kappa), p)  # 1 down to 1/sqrt(kappa)
    X = rng.normal(size=(n, p)) * scales
    theta = 0.5 * rng.normal(size=p) / scales  # each feature adds a similar logit
    y = (rng.random(n) < sigmoid(X @ theta)).astype(int)
    return X, y


def _counting(objective: Objective):
    """A copy of ``objective`` that counts loss calls; ``grad`` logs the count so far."""
    count = [0]
    log: list[int] = []

    def loss(w, idx=None):
        count[0] += 1
        return objective.loss(w, idx)

    def grad(w, idx=None):
        log.append(count[0])
        return objective.grad(w, idx)

    return replace(objective, loss=loss, grad=grad), count, log


def _first_below(gaps, tol):
    hits = np.flatnonzero(np.asarray(gaps) < tol)
    return float(hits[0]) if hits.size else np.nan


def run_solvers(X, y) -> dict:
    """Run the three solvers on the logistic loss from LogisticRegression's default start."""
    A = add_intercept(X)
    T = np.asarray(y, dtype=float)[:, None]
    objective = nll_objective(Bernoulli(), A, T)
    n = A.shape[0]
    L = np.linalg.eigvalsh(A.T @ A).max() / (4 * n)
    start = LogisticRegression()
    start.family = Bernoulli()
    theta0 = start._initial_theta(T, A.shape[1]).ravel()
    optimisers = {
        SOLVERS[0]: GradientDescent(lr=1 / L, line_search=False, tol=1e-12, max_iter=100_000),
        SOLVERS[1]: GradientDescent(lr=10 / L, line_search=True, tol=1e-12, max_iter=100_000),
        SOLVERS[2]: Newton(tol=1e-8),
    }
    results = {}
    for label, opt in optimisers.items():
        counted, count, log = _counting(objective)
        res = opt.minimize(counted, theta0)
        k = len(res.loss_history)
        evals = np.array((log + [count[0]] * k)[:k])  # pad when the last grad was skipped
        results[label] = dict(loss=res.loss_history, evals=evals, theta=res.x)
    J_star = results[SOLVERS[2]]["loss"][-1]
    for r in results.values():
        r["gap"] = np.maximum(r["loss"] - J_star, FLOOR)
    return dict(solvers=results, J_star=J_star, L=L)


def cost_vs_kappa(kappas=(1, 10, 100, 1000), tol=1e-8, seed=0, **problem) -> dict:
    """Iterations and loss evaluations each solver needs to reach ``J - J* < tol``."""
    out = {"kappas": np.asarray(kappas, dtype=float)}
    out.update({s: {"iterations": [], "evals": []} for s in SOLVERS})
    for kappa in kappas:
        run = run_solvers(*make_problem(kappa, seed=seed, **problem))
        for s in SOLVERS:
            r = run["solvers"][s]
            k = _first_below(r["gap"], tol)
            out[s]["iterations"].append(k)
            out[s]["evals"].append(np.nan if np.isnan(k) else float(r["evals"][int(k)]))
    for s in SOLVERS:
        out[s] = {key: np.array(v) for key, v in out[s].items()}
    return out


def plot(single, sweep, path) -> None:
    """Save the two-panel figure to ``path``."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (left, right) = plt.subplots(1, 2, figsize=(11, 4.2))
    for s in SOLVERS:
        gap = single["solvers"][s]["gap"]
        left.semilogy(np.arange(len(gap)), gap, color=COLOURS[s], label=s)
    left.set(xlabel="iteration k", ylabel="J(θ_k) − J*", title="Convergence at κ = 100")
    left.legend(frameon=False)
    # linear k axis: linear convergence is a straight line, quadratic a cliff

    kappas = sweep["kappas"]
    for s in SOLVERS:
        right.loglog(kappas, sweep[s]["iterations"], "-o", color=COLOURS[s], label=f"{s}: iterations")
        right.loglog(kappas, sweep[s]["evals"], "--s", color=COLOURS[s], alpha=0.7,
                     label=f"{s}: loss evaluations")
    right.set(xlabel="condition number κ of the feature covariance",
              ylabel="work to reach J − J* < 1e-8", title="Cost against conditioning")
    right.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=str(Path(__file__).with_suffix(".png")))
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    single = run_solvers(*make_problem(100, seed=args.seed))
    sweep = cost_vs_kappa(seed=args.seed)
    for s in SOLVERS:
        print(f"{s:28s} iterations {sweep[s]['iterations']}  evals {sweep[s]['evals']}")
    plot(single, sweep, args.out)
    print(f"saved {args.out}")


if __name__ == "__main__":
    main()
