import importlib.util
from pathlib import Path

import numpy as np
import pytest

from mlfs.glm.logistic import LogisticRegression

_path = Path(__file__).resolve().parents[1] / "experiments" / "glm_newton_vs_gd.py"
_spec = importlib.util.spec_from_file_location("glm_newton_vs_gd", _path)
ex = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ex)

N = 200


@pytest.mark.parametrize("kappa", [1, 10])
def test_make_problem(kappa):
    X, y = ex.make_problem(kappa, n=N)
    assert X.shape == (N, 10) and y.shape == (N,)
    assert set(np.unique(y)) <= {0, 1}
    # sample-covariance spread is noisy at n = 200 (about 2.5 at kappa = 1), so
    # check the conditioning on a larger draw
    eig = np.linalg.eigvalsh(np.cov(ex.make_problem(kappa, n=2000)[0].T))
    assert kappa / 2 <= eig.max() / eig.min() <= 2 * kappa
    with pytest.raises(ValueError):
        ex.make_problem(0.5)


def test_run_solvers_sequences_and_newton_matches_model():
    X, y = ex.make_problem(10, n=N)
    run = ex.run_solvers(X, y)
    for label, r in run["solvers"].items():
        assert len(r["gap"]) == len(r["evals"])
        assert np.all(r["gap"] >= 0)
        # Line search and Newton accept only strict decreases. Fixed-step GD has
        # no such guard, so at round-off level its loss can rise by an ulp
        # (1.1e-16 on a loss of about 0.6); allow a few ulps there.
        slack = 1e-15 if label == ex.SOLVERS[0] else 0.0
        assert np.all(np.diff(r["gap"]) <= slack)
        assert np.all(np.diff(r["evals"]) >= 1)  # at least one evaluation per iteration
        assert r["evals"][0] >= 1
    model = LogisticRegression().fit(X, y)
    np.testing.assert_allclose(run["solvers"][ex.SOLVERS[2]]["theta"],
                               model.theta_.ravel(), atol=1e-8)


def test_cost_vs_kappa():
    sweep = ex.cost_vs_kappa(kappas=(1, 10), n=N)
    assert np.all(sweep[ex.SOLVERS[2]]["iterations"] < 10)
    gd = sweep[ex.SOLVERS[0]]["iterations"]
    assert gd[1] > gd[0]


def test_plot_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    X, y = ex.make_problem(10, n=N)
    path = tmp_path / "fig.png"
    ex.plot(ex.run_solvers(X, y), ex.cost_vs_kappa(kappas=(1, 10), n=N), path)
    assert path.stat().st_size > 0
