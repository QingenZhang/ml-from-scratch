import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression

from mlfs.core.gradcheck import check_grad
from mlfs.linear.lwr import LocallyWeightedRegression, lwr_weights


@pytest.fixture
def data3d(rng):
    X = rng.normal(size=(150, 3))
    y = np.sin(X[:, 0]) + X[:, 1] ** 2 - 0.5 * X[:, 2] + 0.1 * rng.normal(size=150)
    return X, y


def notes_weights(X, x, tau):
    """The notes' formula, without the max-1 rescaling."""
    return np.exp(-np.sum((X - x) ** 2, axis=1) / (2 * tau**2))


def test_gradient_check_and_local_optimum(rng, data3d):
    X, y = data3d
    x = rng.normal(size=3)
    w = notes_weights(X, x, 1.0)
    A = np.column_stack([np.ones(len(y)), X])
    f = lambda t: 0.5 * np.sum(w * (A @ t - y) ** 2)
    g = lambda t: A.T @ (w * (A @ t - y))
    assert check_grad(f, g, rng.normal(size=4))
    coef, b = LocallyWeightedRegression(tau=1.0).fit(X, y).local_fit(x)
    assert np.linalg.norm(g(np.r_[b, coef])) < 1e-8


@pytest.mark.parametrize("tau", [0.3, 1.0, 3.0])
def test_matches_weighted_sklearn(rng, data3d, tau):
    X, y = data3d
    Q = rng.normal(size=(10, 3))
    ours = LocallyWeightedRegression(tau=tau).fit(X, y).predict(Q)
    ref = [SkLinearRegression().fit(X, y, sample_weight=notes_weights(X, q, tau))
           .predict(q[None])[0] for q in Q]
    np.testing.assert_allclose(ours, ref, atol=1e-6)


def test_large_tau_is_global_ols(data3d):
    X, y = data3d
    ours = LocallyWeightedRegression(tau=1e6).fit(X, y).predict(X)
    np.testing.assert_allclose(ours, SkLinearRegression().fit(X, y).predict(X), atol=1e-6)


@pytest.mark.parametrize("tau", [0.1, 1.0, 10.0])
def test_reproduces_linear_function(rng, tau):
    X = rng.normal(size=(60, 2))
    y = X @ np.array([2.0, -1.0]) + 0.5
    Q = rng.normal(size=(8, 2))
    pred = LocallyWeightedRegression(tau=tau).fit(X, y).predict(Q)
    np.testing.assert_allclose(pred, Q @ np.array([2.0, -1.0]) + 0.5, atol=1e-8)


def test_small_tau_interpolates(rng):
    x = np.sort(rng.uniform(0, 10, size=30))[:, None]
    y = np.sin(x[:, 0]) + 0.3 * rng.normal(size=30)
    pred = LocallyWeightedRegression(tau=1e-3).fit(x, y).predict(x)
    np.testing.assert_allclose(pred, y, atol=1e-6)


def test_far_query_stays_finite(data3d):
    X, y = data3d
    W = lwr_weights(X, np.full((2, 3), 50.0), tau=0.05)
    np.testing.assert_array_equal(W.max(axis=1), 1.0)
    pred = LocallyWeightedRegression(tau=0.05).fit(X, y).predict(np.full((1, 3), 50.0))
    assert np.all(np.isfinite(pred))


def test_beats_ols_on_nonlinear_data(rng):
    x = rng.uniform(-3, 3, size=(200, 1))
    y = np.sin(2 * x[:, 0]) + 0.1 * rng.normal(size=200)
    xt = rng.uniform(-3, 3, size=(100, 1))
    yt = np.sin(2 * xt[:, 0])
    lwr = np.mean((LocallyWeightedRegression(tau=0.5).fit(x, y).predict(xt) - yt) ** 2)
    ols = np.mean((SkLinearRegression().fit(x, y).predict(xt) - yt) ** 2)
    assert lwr < ols


def test_errors_and_inputs_unchanged(data3d):
    X, y = data3d
    with pytest.raises(ValueError):
        LocallyWeightedRegression(tau=0.0)
    with pytest.raises(ValueError):
        lwr_weights(X, X, tau=-1.0)
    with pytest.raises(RuntimeError):
        LocallyWeightedRegression().predict(X)
    model = LocallyWeightedRegression()
    X0, y0 = X.copy(), y.copy()
    model.fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :2])
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    X[0, 0] = 99.0  # the model keeps its own copy
    assert model.X_[0, 0] == X0[0, 0]
    assert 0 < model.score(X0, y0) <= 1


def test_without_intercept_matches_weighted_sklearn(rng, data3d):
    X, y = data3d
    Q = rng.normal(size=(5, 3))
    ours = LocallyWeightedRegression(tau=1.0, fit_intercept=False).fit(X, y).predict(Q)
    ref = [SkLinearRegression(fit_intercept=False)
           .fit(X, y, sample_weight=notes_weights(X, q, 1.0)).predict(q[None])[0] for q in Q]
    np.testing.assert_allclose(ours, ref, atol=1e-6)
    coef, b = LocallyWeightedRegression(tau=1.0, fit_intercept=False).fit(X, y).local_fit(Q[0])
    assert b == 0.0 and coef.shape == (3,)
