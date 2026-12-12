import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression

from mlfs.core.gradcheck import check_grad
from mlfs.linear.ols import (LinearRegression, center_data, solve_normal, solve_qr,
                             solve_svd)

SOLVERS = ["normal", "qr", "svd"]


def ols_loss(X, y):
    return (lambda b: 0.5 * np.mean((X @ b - y) ** 2),
            lambda b: X.T @ (X @ b - y) / len(y))


def test_gradient_check_and_normal_equations_hold(rng, reg_data):
    X, y, _ = reg_data
    Xc, yc, _, _ = center_data(X, y)
    f, g = ols_loss(Xc, yc)
    assert check_grad(f, g, rng.normal(size=X.shape[1]))
    for solver in SOLVERS:
        coef = LinearRegression(solver=solver).fit(X, y).coef_
        assert np.linalg.norm(g(coef)) < 1e-10


@pytest.mark.parametrize("solver", SOLVERS)
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(reg_data, solver, fit_intercept):
    X, y, _ = reg_data
    ours = LinearRegression(solver=solver, fit_intercept=fit_intercept).fit(X, y)
    ref = SkLinearRegression(fit_intercept=fit_intercept).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-6)
    np.testing.assert_allclose(ours.predict(X), ref.predict(X), atol=1e-6)


@pytest.mark.parametrize("solver", SOLVERS)
def test_residual_orthogonal_and_sums_to_zero(reg_data, solver):
    X, y, _ = reg_data
    model = LinearRegression(solver=solver).fit(X, y)
    r = y - model.predict(X)
    Xc = X - X.mean(axis=0)
    assert np.linalg.norm(Xc.T @ r) <= 1e-8
    assert abs(r.sum()) <= 1e-8


def test_normal_equations_lose_accuracy_on_ill_conditioned_data(ill_data):
    X, y, coef = ill_data
    assert np.linalg.cond(X) > 1e5

    def err(b):
        return np.linalg.norm(b - coef) / np.linalg.norm(coef)

    e_normal = err(solve_normal(X, y))
    e_qr = err(solve_qr(X, y))
    e_svd = err(solve_svd(X, y)[0])
    assert e_qr * 1000 < e_normal
    assert e_svd * 1000 < e_normal


def test_svd_gives_minimum_norm_solution_when_wide(rng, wide_data):
    X, y = wide_data
    coef, rank, s = solve_svd(X, y)
    assert rank == 20 and s.shape == (20,)
    assert np.linalg.norm(X @ coef - y) < 1e-8
    np.testing.assert_allclose(coef, np.linalg.pinv(X) @ y, atol=1e-10)
    # any other exact solution adds a null-space component, which only adds norm
    _, _, Vt = np.linalg.svd(X)
    null = Vt[20:].T @ rng.normal(size=30)
    assert np.linalg.norm(X @ (coef + null) - y) < 1e-8
    assert np.linalg.norm(coef) < np.linalg.norm(coef + null)
    model = LinearRegression(solver="svd").fit(X, y)
    assert model.rank_ == 19  # centring removes one dimension
    assert np.linalg.norm(model.predict(X) - y) < 1e-8


def test_errors(reg_data, wide_data):
    Xw, yw = wide_data
    with pytest.raises(np.linalg.LinAlgError):
        solve_normal(Xw, yw)
    with pytest.raises(np.linalg.LinAlgError):
        solve_qr(Xw, yw)
    with pytest.raises(ValueError):
        LinearRegression(solver="lu")
    with pytest.raises(RuntimeError):
        LinearRegression().predict(Xw)
    X, y, _ = reg_data
    with pytest.raises(ValueError):
        LinearRegression().fit(X, y[:-1])
    with pytest.raises(ValueError):
        LinearRegression().fit(X, y).predict(X[:, :3])


def test_rank_deficient_qr_raises(reg_data):
    X, y, _ = reg_data
    X = np.column_stack([X, X[:, 0]])  # duplicated column
    with pytest.raises(np.linalg.LinAlgError):
        solve_qr(X, y)


def test_inputs_not_modified(reg_data):
    X, y, _ = reg_data
    X0, y0 = X.copy(), y.copy()
    for solver in SOLVERS:
        LinearRegression(solver=solver).fit(X, y)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)


def test_score_is_r2(reg_data):
    X, y, _ = reg_data
    model = LinearRegression().fit(X, y)
    assert model.score(X, y) == pytest.approx(SkLinearRegression().fit(X, y).score(X, y))
