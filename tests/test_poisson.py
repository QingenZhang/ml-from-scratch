"""Tests for mlfs/glm/poisson.py."""

import numpy as np
import pytest
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance as sk_deviance

from mlfs.core.gradcheck import check_grad, rel_error
from mlfs.core.validation import add_intercept
from mlfs.glm.base import nll_objective
from mlfs.glm.poisson import Poisson, PoissonRegression, mean_poisson_deviance

ALPHAS = [0.0, 0.01, 1.0]


def _objective(X, y, alpha=0.0, fit_intercept=True):
    A = add_intercept(X, fit_intercept)
    return A, nll_objective(Poisson(), A, y[:, None], alpha, fit_intercept)


# ------------------------------------------------------------ 1. gradient check


def test_family_derivatives(rng, jacobian):
    fam = Poisson()
    eta = rng.normal(size=(7, 1))
    assert check_grad(lambda e: fam.log_partition(e).sum(), fam.mean, eta)
    J = jacobian(lambda e: fam.mean(e[:, None])[:, 0], eta[:, 0])
    np.testing.assert_allclose(np.diag(J), fam.covariance(eta)[:, 0, 0], rtol=1e-7)


@pytest.mark.parametrize("alpha", [0.0, 0.1])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_loss_gradient_hessian(count_data, rng, jacobian, alpha, fit_intercept):
    X, y = count_data
    A, obj = _objective(X, y, alpha, fit_intercept)
    theta = 0.3 * rng.normal(size=A.shape[1])
    assert check_grad(obj.loss, obj.grad, theta)
    assert rel_error(obj.hess(theta), jacobian(obj.grad, theta)) < 1e-6


# ------------------------------------------------ 2. agreement with scikit-learn


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(count_data, alpha, fit_intercept):
    X, y = count_data
    sk = PoissonRegressor(alpha=alpha, solver="newton-cholesky", tol=1e-12,
                          max_iter=10_000, fit_intercept=fit_intercept).fit(X, y)
    m = PoissonRegression(alpha=alpha, fit_intercept=fit_intercept).fit(X, y)
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-6)
    assert m.intercept_ == pytest.approx(sk.intercept_, abs=1e-6)
    assert m.score(X, y) == pytest.approx(sk.score(X, y), abs=1e-8)
    g = PoissonRegression(solver="gd", alpha=alpha, fit_intercept=fit_intercept,
                          tol=1e-9).fit(X, y)
    np.testing.assert_allclose(g.coef_, sk.coef_, atol=1e-5)


def test_deviance_matches_sklearn(count_data, rng):
    _, y = count_data
    y = y.copy()
    y[:50] = 0.0
    mu = rng.uniform(0.5, 5.0, size=y.size)
    assert mean_poisson_deviance(y, mu) == pytest.approx(sk_deviance(y, mu), abs=1e-12)
    with pytest.raises(ValueError):
        mean_poisson_deviance(y, -mu)
    with pytest.raises(ValueError):
        mean_poisson_deviance(-y - 1, mu)
    with pytest.raises(ValueError):
        mean_poisson_deviance(y, mu[:-1])


# ---------------------------------------------------------------- 3. invariants


@pytest.mark.parametrize("alpha", ALPHAS)
def test_newton_converges_fast_from_either_start(count_data, alpha):
    X, y = count_data
    for theta0 in (None, np.zeros(X.shape[1] + 1)):
        m = PoissonRegression(alpha=alpha).fit(X, y, theta0=theta0)
        assert m.converged_ and m.n_iter_ < 10


@pytest.mark.parametrize("solver", ["newton", "gd"])
def test_log_likelihood_never_decreases(count_data, solver):
    m = PoissonRegression(solver=solver).fit(*count_data)
    assert np.all(np.diff(m.loss_history_) <= 0)


def test_start_matters_for_gd(rng):
    X = 0.3 * rng.normal(size=(500, 5))
    y = rng.poisson(np.exp(X @ rng.normal(size=5) + 3.0)).astype(float)
    assert y.mean() > 20
    default = PoissonRegression(solver="gd").fit(X, y)
    zeros = PoissonRegression(solver="gd").fit(X, y, theta0=np.zeros(6))
    assert default.n_iter_ < zeros.n_iter_


def test_default_start_zero_intercept_gradient(count_data):
    X, y = count_data
    A, obj = _objective(X, y)
    m = PoissonRegression()
    m.family = Poisson()
    theta0 = m._initial_theta(y[:, None], A.shape[1])
    assert theta0[0, 0] == pytest.approx(np.log(y.mean()))
    assert abs(obj.grad(theta0.ravel())[0]) < 1e-12


@pytest.mark.parametrize("c", [-2.0, 1.0, 3.0])
def test_curvature_scales_with_intercept(count_data, rng, c):
    X, y = count_data
    A, obj = _objective(X, y)
    theta = 0.3 * rng.normal(size=A.shape[1])
    shifted = theta.copy()
    shifted[0] += c
    assert rel_error(obj.hess(shifted), np.exp(c) * obj.hess(theta)) < 1e-10


def test_score_identity(count_data):
    X, y = count_data
    m = PoissonRegression().fit(X, y)
    expected = 1 - mean_poisson_deviance(y, m.predict(X)) / mean_poisson_deviance(
        y, np.full_like(y, y.mean()))
    assert m.score(X, y) == pytest.approx(expected, abs=1e-14)
    assert abs(PoissonRegression(alpha=1e4).fit(X, y).score(X, y)) < 1e-4


def test_family_identities():
    fam = Poisson()
    eta = np.linspace(-2, 3, 11)[:, None]
    np.testing.assert_allclose(fam.link(fam.mean(eta)), eta, atol=1e-12)
    ys = np.arange(201, dtype=float)
    for e in eta[:, 0]:
        total = np.exp(fam.log_base_measure(ys) + e * ys
                       - fam.log_partition(np.array([[e]]))).sum()
        assert total == pytest.approx(1.0, abs=1e-12)


# ----------------------------------------------------------------- 4. behaviour


def test_bad_targets(count_data):
    X, y = count_data
    with pytest.raises(ValueError):
        PoissonRegression().fit(X, -y)
    bad = y.copy()
    bad[0] = np.nan
    with pytest.raises(ValueError):
        PoissonRegression().fit(X, bad)
    with pytest.raises(ValueError):
        PoissonRegression().fit(X, np.zeros_like(y))


def test_non_integer_targets_and_positive_predictions(count_data):
    X, y = count_data
    X0, y0 = X.copy(), y.copy()
    m = PoissonRegression().fit(X, y + 0.5)
    assert np.all(m.predict(X) > 0)
    assert np.isfinite(m.log_likelihood(X, y + 0.5))
    PoissonRegression().fit(X, y)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
