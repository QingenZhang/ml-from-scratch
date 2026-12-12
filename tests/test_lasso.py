import warnings

import numpy as np
import pytest
from sklearn.linear_model import Lasso as SkLasso

from mlfs.core.gradcheck import check_grad
from mlfs.linear.base import center_data
from mlfs.linear.lasso import Lasso, alpha_max, lasso_path, soft_threshold
from mlfs.linear.ols import LinearRegression

TIGHT = dict(tol=1e-10, max_iter=100000)


@pytest.fixture
def sparse_data(rng):
    n, p = 100, 20
    X = rng.normal(size=(n, p))
    coef = np.zeros(p)
    coef[:5] = [3.0, -2.0, 1.5, 1.0, -0.5]
    y = X @ coef + 0.5 + 0.1 * rng.normal(size=n)
    return X, y


def test_smooth_gradient_and_kkt(rng, sparse_data):
    X, y = sparse_data
    Xc, yc, _, _ = center_data(X, y)
    n = len(yc)
    f = lambda b: np.sum((yc - Xc @ b) ** 2) / (2 * n)
    g = lambda b: -Xc.T @ (yc - Xc @ b) / n
    assert check_grad(f, g, rng.normal(size=X.shape[1]))
    alpha = 0.1
    beta = Lasso(alpha, **TIGHT).fit(X, y).coef_
    corr = Xc.T @ (yc - Xc @ beta) / n
    nz = beta != 0
    assert nz.any() and (~nz).any()
    np.testing.assert_allclose(corr[nz], alpha * np.sign(beta[nz]), atol=1e-6)
    assert np.all(np.abs(corr[~nz]) <= alpha + 1e-6)


@pytest.mark.parametrize("frac", [0.5, 0.1, 0.01])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(sparse_data, frac, fit_intercept):
    X, y = sparse_data
    alpha = frac * alpha_max(X, y, fit_intercept)
    ours = Lasso(alpha, fit_intercept, **TIGHT).fit(X, y)
    ref = SkLasso(alpha=alpha, fit_intercept=fit_intercept, tol=1e-12,
                  max_iter=100000).fit(X, y)
    np.testing.assert_allclose(ours.coef_, ref.coef_, atol=1e-6)
    np.testing.assert_allclose(ours.intercept_, ref.intercept_, atol=1e-6)


def test_path_matches_sklearn(sparse_data):
    X, y = sparse_data
    alphas, coefs, intercepts = lasso_path(X, y, n_alphas=20, **TIGHT)
    assert np.all(np.diff(alphas) < 0)
    for a, c, b in zip(alphas, coefs, intercepts):
        ref = SkLasso(alpha=a, tol=1e-12, max_iter=100000).fit(X, y)
        np.testing.assert_allclose(c, ref.coef_, atol=1e-6)
        np.testing.assert_allclose(b, ref.intercept_, atol=1e-6)


def test_exact_zeros(sparse_data):
    X, y = sparse_data
    a_max = alpha_max(X, y)
    for a in [a_max, 2 * a_max]:
        assert np.all(Lasso(a).fit(X, y).coef_ == 0.0)
    assert np.count_nonzero(Lasso(0.99 * a_max, **TIGHT).fit(X, y).coef_) == 1
    _, coefs, _ = lasso_path(X, y, n_alphas=50, eps=1e-4, **TIGHT)
    counts = np.count_nonzero(coefs, axis=1)
    assert counts[0] == 0 and counts[-1] == X.shape[1]


def test_orthogonal_design_is_soft_thresholded_ols(rng):
    n, p = 50, 5
    Q, _ = np.linalg.qr(rng.normal(size=(n, p)))
    X = Q * np.sqrt(n)                      # X^T X / n = I
    y = X @ rng.normal(size=p) + 0.1 * rng.normal(size=n)
    alpha = 0.3
    beta_ols = X.T @ y / n
    ours = Lasso(alpha, fit_intercept=False, **TIGHT).fit(X, y).coef_
    np.testing.assert_allclose(ours, soft_threshold(beta_ols, alpha), atol=1e-10)


def test_objective_never_increases(sparse_data):
    X, y = sparse_data
    h = Lasso(0.05, **TIGHT).fit(X, y).loss_history_
    assert np.all(np.diff(h) <= 1e-12)


def test_tiny_alpha_is_ols(sparse_data):
    X, y = sparse_data
    ours = Lasso(1e-8, **TIGHT).fit(X, y)
    np.testing.assert_allclose(ours.coef_, LinearRegression().fit(X, y).coef_, atol=1e-5)


def test_soft_threshold():
    z = np.array([-3.0, -1.0, -0.5, 0.0, 0.5, 1.0, 3.0])
    np.testing.assert_array_equal(soft_threshold(z, 1.0), [-2.0, 0, 0, 0, 0, 0, 2.0])
    assert soft_threshold(2.5, 1.0) == 1.5
    with pytest.raises(ValueError):
        soft_threshold(z, -1.0)


def test_errors_warning_and_inputs_unchanged(sparse_data):
    X, y = sparse_data
    with pytest.raises(ValueError):
        Lasso(alpha=-0.1)
    with pytest.raises(ValueError):
        Lasso().fit(X, y, coef_init=np.zeros(3))
    with pytest.warns(RuntimeWarning):
        m = Lasso(0.01, max_iter=1, tol=1e-12).fit(X, y)
    assert not m.converged_
    X0, y0, c0 = X.copy(), y.copy(), np.ones(X.shape[1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Lasso(0.1).fit(X, y, coef_init=c0)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    np.testing.assert_array_equal(c0, 1.0)
