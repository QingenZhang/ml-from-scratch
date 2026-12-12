import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression

from mlfs.core.gradcheck import check_grad
from mlfs.core.optim import Newton
from mlfs.core.validation import add_intercept
from mlfs.linear.lms import LMSRegressor, squared_loss_objective


def largest_eig(X):
    A = add_intercept(X, True)
    return np.linalg.eigvalsh(A.T @ A / len(A))[-1]


def ols_loss(X, y):
    ref = SkLinearRegression().fit(X, y)
    return 0.5 * np.mean((ref.predict(X) - y) ** 2), ref


def test_gradient_check_full_and_minibatch(rng, reg_data):
    X, y, _ = reg_data
    A = add_intercept(X, True)
    obj = squared_loss_objective(A, y)
    theta = rng.normal(size=A.shape[1])
    assert check_grad(lambda t: obj.loss(t, None), lambda t: obj.grad(t, None), theta)
    idx = rng.choice(len(y), size=16, replace=False)
    assert check_grad(lambda t: obj.loss(t, idx), lambda t: obj.grad(t, idx), theta)
    np.testing.assert_allclose(obj.hess(theta, None), A.T @ A / len(y))
    assert obj.n_samples == len(y)


def test_batch_matches_sklearn(reg_data):
    X, y, _ = reg_data
    model = LMSRegressor(solver="batch", lr=0.5, tol=1e-10).fit(X, y)
    ref = SkLinearRegression().fit(X, y)
    assert model.converged_
    np.testing.assert_allclose(model.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(model.intercept_, ref.intercept_, atol=1e-6)


def test_stochastic_gets_close(reg_data):
    X, y, _ = reg_data
    model = LMSRegressor(solver="stochastic", lr=0.01, n_epochs=50).fit(X, y)
    best, ref = ols_loss(X, y)
    np.testing.assert_allclose(model.coef_, ref.coef_, atol=2e-2)
    np.testing.assert_allclose(model.intercept_, ref.intercept_, atol=2e-2)
    assert model.loss_history_[-1] <= 1.2 * best
    assert not model.converged_
    assert len(model.loss_history_) == 51


def test_batch_loss_is_nonincreasing_below_2_over_L(reg_data):
    X, y, _ = reg_data
    L = largest_eig(X)
    model = LMSRegressor(solver="batch", lr=1.9 / L, max_iter=300).fit(X, y)
    assert np.all(np.diff(model.loss_history_) <= 1e-12)


def test_batch_diverges_above_2_over_L(reg_data):
    X, y, _ = reg_data
    L = largest_eig(X)
    with pytest.raises(FloatingPointError), np.errstate(over="ignore", invalid="ignore"):
        LMSRegressor(solver="batch", lr=2.1 / L, max_iter=100000).fit(X, y)


def test_newton_solves_in_one_step(reg_data):
    X, y, _ = reg_data
    A = add_intercept(X, True)
    res = Newton().minimize(squared_loss_objective(A, y), np.zeros(A.shape[1]))
    ref = SkLinearRegression().fit(X, y)
    assert res.n_iter == 1
    np.testing.assert_allclose(res.x, np.r_[ref.intercept_, ref.coef_], atol=1e-10)


def test_smaller_lr_gets_closer(reg_data):
    X, y, _ = reg_data
    ref = SkLinearRegression().fit(X, y)

    def dist(lr):
        m = LMSRegressor(solver="stochastic", lr=lr, n_epochs=200).fit(X, y)
        return np.linalg.norm(np.r_[m.intercept_, m.coef_] - np.r_[ref.intercept_, ref.coef_])

    assert dist(0.002) < dist(0.02)


def test_reproducible_with_seed(reg_data):
    X, y, _ = reg_data
    a = LMSRegressor(solver="stochastic", n_epochs=5, seed=3).fit(X, y)
    b = LMSRegressor(solver="stochastic", n_epochs=5, seed=3).fit(X, y)
    np.testing.assert_array_equal(a.coef_, b.coef_)


def test_without_intercept(rng):
    X = rng.normal(size=(200, 4))
    y = X @ rng.normal(size=4) + 0.1 * rng.normal(size=200)
    model = LMSRegressor(lr=0.5, tol=1e-10, fit_intercept=False).fit(X, y)
    ref = SkLinearRegression(fit_intercept=False).fit(X, y)
    assert model.intercept_ == 0.0
    np.testing.assert_allclose(model.coef_, ref.coef_, atol=1e-6)


def test_errors_and_inputs_unchanged(reg_data):
    X, y, _ = reg_data
    with pytest.raises(ValueError):
        LMSRegressor(solver="adam")
    with pytest.raises(ValueError):
        LMSRegressor().fit(X, y, theta0=np.zeros(3))
    X0, y0, t0 = X.copy(), y.copy(), np.ones(X.shape[1] + 1)
    t_copy = t0.copy()
    LMSRegressor(lr=0.5).fit(X, y, theta0=t0)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_array_equal(t0, t_copy)


def test_default_lr_diverges_on_uncentred_features(reg_data):
    # The ones column makes the problem ill-conditioned when features have a
    # large mean: L grows to about 1 + mean^2 * p, so lr=0.1 exceeds 2/L.
    X, y, _ = reg_data
    Xs = X + 3.0
    assert 0.1 > 2.0 / largest_eig(Xs)
    with pytest.raises(FloatingPointError), np.errstate(over="ignore", invalid="ignore"):
        LMSRegressor().fit(Xs, y)
    # line search, or centring the features, fixes it
    ref = SkLinearRegression().fit(Xs, y)
    ls = LMSRegressor(line_search=True, lr=1.0, max_iter=20000, tol=1e-8).fit(Xs, y)
    np.testing.assert_allclose(ls.coef_, ref.coef_, atol=1e-4)
    centred = LMSRegressor().fit(Xs - Xs.mean(axis=0), y)
    np.testing.assert_allclose(centred.coef_, ref.coef_, atol=1e-6)
