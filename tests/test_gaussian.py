"""Tests for mlfs/glm/gaussian.py: OLS is a GLM (notes 3.2.1).

The test imports both ``glm`` and ``linear``; the packages do not import each other.
"""

import numpy as np
import pytest
from sklearn.linear_model import Ridge as SkRidge

from mlfs.core.gradcheck import check_grad
from mlfs.core.validation import add_intercept
from mlfs.glm.base import nll_objective
from mlfs.glm.gaussian import Gaussian, GaussianRegression
from mlfs.linear.ols import LinearRegression
from mlfs.linear.ridge import Ridge


def _objective(X, y, alpha=0.0, fit_intercept=True):
    A = add_intercept(X, fit_intercept)
    return A, nll_objective(Gaussian(), A, y[:, None], alpha, fit_intercept)


# ------------------------------------------------------------ 1. gradient check


def test_family_derivatives(rng):
    fam = Gaussian()
    eta = rng.normal(size=(7, 1))
    assert check_grad(lambda e: fam.log_partition(e).sum(), fam.mean, eta)
    np.testing.assert_array_equal(fam.covariance(eta), np.ones((7, 1, 1)))


@pytest.mark.parametrize("alpha", [0.0, 0.1])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_loss_gradient_hessian(reg_data, rng, alpha, fit_intercept):
    X, y, _ = reg_data
    A, obj = _objective(X, y, alpha, fit_intercept)
    theta = rng.normal(size=A.shape[1])
    assert check_grad(obj.loss, obj.grad, theta)
    mask = np.ones(A.shape[1])
    if fit_intercept:
        mask[0] = 0.0
    H = A.T @ A / len(y) + alpha * np.diag(mask)
    np.testing.assert_allclose(obj.hess(theta), H, atol=1e-12)
    np.testing.assert_allclose(obj.hess(10 * theta), H, atol=1e-12)  # independent of theta


# ---------------------------------------------------- 2. agreement with OLS


@pytest.mark.parametrize("solver", ["normal", "qr", "svd"])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_linear_regression(reg_data, solver, fit_intercept):
    X, y, _ = reg_data
    ols = LinearRegression(solver=solver, fit_intercept=fit_intercept).fit(X, y)
    glm = GaussianRegression(fit_intercept=fit_intercept).fit(X, y)
    assert glm.n_iter_ == 1 and glm.converged_
    np.testing.assert_allclose(glm.coef_, ols.coef_, atol=1e-8)
    assert glm.intercept_ == pytest.approx(ols.intercept_, abs=1e-8)
    np.testing.assert_allclose(glm.predict(X), ols.predict(X), atol=1e-8)
    assert glm.score(X, y) == pytest.approx(ols.score(X, y), abs=1e-10)


def test_gd_matches_linear_regression(reg_data):
    X, y, _ = reg_data
    ols = LinearRegression().fit(X, y)
    gd = GaussianRegression(solver="gd", tol=1e-10).fit(X, y)
    np.testing.assert_allclose(gd.coef_, ols.coef_, atol=1e-6)
    assert gd.intercept_ == pytest.approx(ols.intercept_, abs=1e-6)


# -------------------------------------------------- 3. agreement with ridge


@pytest.mark.parametrize("alpha", [0.01, 1.0])
def test_matches_ridge(reg_data, alpha):
    X, y, _ = reg_data
    n = len(y)
    glm = GaussianRegression(alpha=alpha).fit(X, y)
    for ref in (Ridge(alpha=alpha * n).fit(X, y), SkRidge(alpha=alpha * n).fit(X, y)):
        np.testing.assert_allclose(glm.coef_, ref.coef_, atol=1e-8)
        assert glm.intercept_ == pytest.approx(ref.intercept_, abs=1e-8)


# ---------------------------------------------------------------- 4. invariants


def test_loss_and_log_likelihood_are_least_squares(reg_data):
    X, y, _ = reg_data
    m = GaussianRegression().fit(X, y)
    mse = np.mean((y - m.predict(X)) ** 2)
    # the loss leaves out log b(y) = -y^2/2 - log(2 pi)/2, which is constant in theta
    assert m.loss_history_[-1] + 0.5 * np.mean(y ** 2) == pytest.approx(0.5 * mse, abs=1e-12)
    assert m.log_likelihood(X, y) == pytest.approx(-0.5 * mse - 0.5 * np.log(2 * np.pi),
                                                   abs=1e-12)


def test_one_newton_step_from_anywhere(reg_data, rng):
    X, y, _ = reg_data
    ols = LinearRegression().fit(X, y)
    m = GaussianRegression().fit(X, y, theta0=100 * rng.normal(size=X.shape[1] + 1))
    assert m.n_iter_ == 1
    np.testing.assert_allclose(m.coef_, ols.coef_, atol=1e-8)


def test_default_start(reg_data):
    X, y, _ = reg_data
    A, obj = _objective(X, y)
    m = GaussianRegression()
    m.family = Gaussian()
    theta0 = m._initial_theta(y[:, None], A.shape[1])
    assert theta0[0, 0] == pytest.approx(y.mean(), abs=1e-14)
    assert abs(obj.grad(theta0.ravel())[0]) < 1e-12


def test_family_identities(rng):
    fam = Gaussian()
    eta = rng.normal(size=(20, 1)) * 5
    np.testing.assert_array_equal(fam.link(fam.mean(eta)), eta)
    for e in (-3.0, 0.0, 2.5):
        ys = np.linspace(e - 12, e + 12, 20_001)
        dens = np.exp(fam.log_base_measure(ys) + e * ys
                      - fam.log_partition(np.array([[e]])))
        integral = np.sum((dens[1:] + dens[:-1]) / 2 * np.diff(ys))
        assert integral == pytest.approx(1.0, abs=1e-8)


# ----------------------------------------------------------------- 5. behaviour


def test_bad_targets_and_unfitted(reg_data):
    X, y, _ = reg_data
    bad = y.copy()
    bad[3] = np.nan
    with pytest.raises(ValueError):
        GaussianRegression().fit(X, bad)
    with pytest.raises(ValueError):
        GaussianRegression().fit(X, y[:, None])
    with pytest.raises(RuntimeError):
        GaussianRegression().predict(X)


def test_inputs_not_modified(reg_data):
    X, y, _ = reg_data
    X0, y0 = X.copy(), y.copy()
    GaussianRegression().fit(X, y)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)


def test_glm_does_not_import_linear():
    import ast
    from pathlib import Path

    for path in Path(__file__).resolve().parents[1].joinpath("mlfs", "glm").glob("*.py"):
        for node in ast.walk(ast.parse(path.read_text())):
            names = ([a.name for a in node.names] if isinstance(node, ast.Import)
                     else [node.module or ""] if isinstance(node, ast.ImportFrom) else [])
            assert not any(n.startswith("mlfs.linear") for n in names), path.name
