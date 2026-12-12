import numpy as np
import pytest
from sklearn.linear_model import Ridge as SkRidge

from mlfs.core.gradcheck import check_grad
from mlfs.linear.base import center_data
from mlfs.linear.ols import LinearRegression
from mlfs.linear.ridge import Ridge, ridge_solve

SOLVERS = ["cholesky", "svd"]


def ridge_loss(X, y, alpha):
    return (lambda b: np.sum((y - X @ b) ** 2) + alpha * b @ b,
            lambda b: 2 * X.T @ (X @ b - y) + 2 * alpha * b)


def test_gradient_check_and_zero_gradient(rng, reg_data):
    X, y, _ = reg_data
    Xc, yc, _, _ = center_data(X, y)
    f, g = ridge_loss(Xc, yc, 3.0)
    assert check_grad(f, g, rng.normal(size=X.shape[1]))
    for solver in SOLVERS:
        assert np.linalg.norm(g(Ridge(3.0, solver).fit(X, y).coef_)) < 1e-8


@pytest.mark.parametrize("alpha", [0.01, 1.0, 100.0])
@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(reg_data, alpha, solver, fit_intercept):
    X, y, _ = reg_data
    ours = Ridge(alpha, solver, fit_intercept).fit(X, y)
    ref = SkRidge(alpha=alpha, fit_intercept=fit_intercept).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_matches_sklearn_when_wide(wide_data, solver):
    X, y = wide_data
    ours = Ridge(1.0, solver).fit(X, y)
    ref = SkRidge(alpha=1.0).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-6)


def test_shrinkage(reg_data):
    X, y, _ = reg_data
    norms = [np.linalg.norm(Ridge(a).fit(X, y).coef_) for a in np.logspace(-3, 6, 30)]
    assert np.all(np.diff(norms) <= 1e-12)
    assert norms[-1] < 1e-2 * norms[0]


def test_small_alpha_limits(reg_data, wide_data):
    X, y, _ = reg_data
    np.testing.assert_allclose(Ridge(1e-10, "svd").fit(X, y).coef_,
                               LinearRegression().fit(X, y).coef_, atol=1e-6)
    Xw, yw = wide_data
    np.testing.assert_allclose(Ridge(1e-10, "svd").fit(Xw, yw).coef_,
                               LinearRegression().fit(Xw, yw).coef_, atol=1e-6)


def test_primal_and_dual_agree(rng):
    X, y = rng.normal(size=(30, 29)), rng.normal(size=30)
    primal = ridge_solve(X, y, 0.5)               # p <= n: p x p system
    dual = X.T @ np.linalg.solve(X @ X.T + 0.5 * np.eye(30), y)
    np.testing.assert_allclose(primal, dual, atol=1e-10)
    Xw = rng.normal(size=(29, 30))
    yw = rng.normal(size=29)
    dual_ours = ridge_solve(Xw, yw, 0.5)          # p > n: n x n system
    primal_ref = np.linalg.solve(Xw.T @ Xw + 0.5 * np.eye(30), Xw.T @ yw)
    np.testing.assert_allclose(dual_ours, primal_ref, atol=1e-10)


def test_shifting_y_changes_only_the_intercept(reg_data):
    X, y, _ = reg_data
    a, b = Ridge(2.0).fit(X, y), Ridge(2.0).fit(X, y + 7.0)
    np.testing.assert_allclose(a.coef_, b.coef_, atol=1e-12)
    assert b.intercept_ - a.intercept_ == pytest.approx(7.0)


def test_errors_and_inputs_unchanged(reg_data, wide_data):
    with pytest.raises(ValueError):
        Ridge(alpha=-1.0)
    with pytest.raises(ValueError):
        Ridge(solver="lu")
    with pytest.raises(ValueError):
        ridge_solve(np.eye(2), np.ones(2), -1.0)
    Xw, yw = wide_data
    with pytest.raises(np.linalg.LinAlgError):
        ridge_solve(np.column_stack([Xw[:, :10], Xw[:, :10]]), yw, 0.0)  # alpha = 0, rank 10 < p = 20: singular
    X, y, _ = reg_data
    X0, y0 = X.copy(), y.copy()
    Ridge(1.0).fit(X, y)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
