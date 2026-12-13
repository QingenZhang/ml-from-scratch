import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.stats import expon, multivariate_normal, poisson

_path = Path(__file__).resolve().parents[1] / "experiments" / "generative_learning_curve.py"
_spec = importlib.util.spec_from_file_location("generative_learning_curve", _path)
ex = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ex  # dataclasses look their module up here
_spec.loader.exec_module(ex)


@pytest.mark.parametrize("make", ex.PROBLEMS)
def test_sample_shapes(make, rng):
    problem = make()
    X, y = problem.sample(200, rng)
    assert X.shape == (200, problem.p) and y.shape == (200,)
    assert set(np.unique(y)) == {0, 1}


def test_log_odds_are_the_true_log_odds(rng):
    g = ex.gaussian_problem()
    (m0, m1), cov = g.truth["means"], g.truth["cov"]
    Z = rng.normal(size=(50, g.p))
    expected = multivariate_normal.logpdf(Z, m1, cov) - multivariate_normal.logpdf(Z, m0, cov)
    np.testing.assert_allclose(g.log_odds(Z), expected, atol=1e-10)
    d = m1 - m0
    assert np.sqrt(d @ np.linalg.solve(cov, d)) == pytest.approx(2.5)

    pois = ex.poisson_problem()
    lam0, lam1 = pois.truth["rates"]
    K = rng.poisson(2.0, size=(50, pois.p))
    expected = poisson.logpmf(K, lam1).sum(axis=1) - poisson.logpmf(K, lam0).sum(axis=1)
    np.testing.assert_allclose(pois.log_odds(K.astype(float)), expected, atol=1e-10)

    e = ex.exponential_problem()
    lam0, lam1 = e.truth["rates"]
    Z = rng.exponential(size=(50, e.p))
    expected = (expon.logpdf(Z, scale=1 / lam1).sum(axis=1)
                - expon.logpdf(Z, scale=1 / lam0).sum(axis=1))
    np.testing.assert_allclose(e.log_odds(Z), expected, atol=1e-10)


def test_learning_curve_shapes_and_bayes_bound():
    problem = ex.gaussian_problem()
    c = ex.learning_curve(problem, sizes=(20, 300), n_reps=5, n_test=4000)
    np.testing.assert_array_equal(c["sizes"], [20, 300])
    for label in ex.MODELS:
        assert c[label]["mean"].shape == (2,) and c[label]["se"].shape == (2,)
        assert np.all((c[label]["mean"] >= 0) & (c[label]["mean"] <= 1))
        assert c["bayes"] < c[label]["mean"][1] + 0.02
    with pytest.raises(ValueError):
        ex.learning_curve(problem, sizes=(problem.p + 2,))


def test_plot_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    c = ex.learning_curve(ex.exponential_problem(), sizes=(20, 50), n_reps=3, n_test=1000)
    path = tmp_path / "fig.png"
    ex.plot({"a": c, "b": c}, path)
    assert path.stat().st_size > 0
