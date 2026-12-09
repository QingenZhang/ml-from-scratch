import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from mlfs.core.gradcheck import check_grad
from mlfs.core.optim import SGD, GradientDescent, Newton, Objective


def quadratic(rng, p=5, cond=10.0):
    """f(w) = 0.5 w'Aw - b'w with eigenvalues in [1, cond]."""
    Q, _ = np.linalg.qr(rng.normal(size=(p, p)))
    A = Q @ np.diag(np.linspace(1.0, cond, p)) @ Q.T
    b = rng.normal(size=p)
    obj = Objective.from_functions(lambda w: 0.5 * w @ A @ w - b @ w,
                                   lambda w: A @ w - b, lambda w: A)
    return obj, np.linalg.solve(A, b)


def least_squares(rng, n=500, p=4, noise=0.1):
    X = rng.normal(size=(n, p))
    y = X @ rng.normal(size=p) + noise * rng.normal(size=n)
    def loss(w, idx=None):
        Xb, yb = (X, y) if idx is None else (X[idx], y[idx])
        return 0.5 * np.mean((Xb @ w - yb) ** 2)
    def grad(w, idx=None):
        Xb, yb = (X, y) if idx is None else (X[idx], y[idx])
        return Xb.T @ (Xb @ w - yb) / len(yb)
    return Objective(loss, grad, n_samples=n), np.linalg.lstsq(X, y, rcond=None)[0]


def logistic(X, y):
    def loss(w, idx=None):
        z = X @ w
        return np.mean(np.logaddexp(0, z) - y * z)
    def grad(w, idx=None):
        return X.T @ (1 / (1 + np.exp(-X @ w)) - y) / len(y)
    def hess(w, idx=None):
        p = 1 / (1 + np.exp(-X @ w))
        return (X * (p * (1 - p))[:, None]).T @ X / len(y)
    return Objective(loss, grad, hess, n_samples=len(y))


def is_nonincreasing(h):
    return np.all(np.diff(h) <= 1e-12)


def test_gradient_descent_solves_quadratic(rng):
    obj, w_star = quadratic(rng)
    res = GradientDescent(lr=0.1, max_iter=2000, tol=1e-10).minimize(obj, np.zeros(5))
    assert res.converged
    np.testing.assert_allclose(res.x, w_star, atol=1e-9)
    assert is_nonincreasing(res.loss_history)
    assert len(res.loss_history) == res.n_iter + 1


def test_gradient_descent_line_search_rescues_a_large_step(rng):
    obj, w_star = quadratic(rng, cond=10.0)  # lr=1 > 2/L, so plain GD diverges
    with pytest.raises(FloatingPointError), np.errstate(over="ignore", invalid="ignore"):
        GradientDescent(lr=1.0, max_iter=2000).minimize(obj, np.zeros(5))
    res = GradientDescent(lr=1.0, max_iter=5000, tol=1e-6,
                          line_search=True).minimize(obj, np.zeros(5))
    assert res.converged
    np.testing.assert_allclose(res.x, w_star, atol=1e-6)
    assert is_nonincreasing(res.loss_history)


def test_line_search_stops_at_the_precision_limit_instead_of_crawling(rng):
    obj, _ = quadratic(rng, cond=10.0)
    res = GradientDescent(lr=1.0, max_iter=5000, tol=1e-14,
                          line_search=True).minimize(obj, np.zeros(5))
    assert not res.converged and res.n_iter < 1000


def test_newton_solves_quadratic_in_one_step(rng):
    obj, w_star = quadratic(rng, cond=1e4)
    res = Newton().minimize(obj, np.zeros(5))
    assert res.converged and res.n_iter == 1
    np.testing.assert_allclose(res.x, w_star, rtol=1e-8)


def test_newton_logistic_regression_matches_sklearn(rng):
    X = rng.normal(size=(300, 3))
    w_true = np.array([1.0, -2.0, 0.5])
    y = (rng.random(300) < 1 / (1 + np.exp(-X @ w_true))).astype(float)
    obj = logistic(X, y)
    assert check_grad(lambda w: obj.loss(w), lambda w: obj.grad(w), rng.normal(size=3))

    res = Newton().minimize(obj, np.zeros(3))
    assert res.converged and res.n_iter < 10
    assert is_nonincreasing(res.loss_history)

    ref = LogisticRegression(C=np.inf, fit_intercept=False, tol=1e-12,
                             max_iter=10_000).fit(X, y)
    np.testing.assert_allclose(res.x, ref.coef_.ravel(), atol=1e-6)


def test_gradient_descent_needs_more_iterations_than_newton(rng):
    X = rng.normal(size=(200, 3))
    y = (X @ np.array([1.0, -1.0, 0.5]) + rng.normal(size=200) > 0).astype(float)
    obj = logistic(X, y)
    newton = Newton().minimize(obj, np.zeros(3))
    gd = GradientDescent(lr=1.0, max_iter=20_000, tol=1e-8).minimize(obj, np.zeros(3))
    assert gd.converged and gd.n_iter > 5 * newton.n_iter
    np.testing.assert_allclose(gd.x, newton.x, atol=1e-6)


def test_newton_handles_indefinite_hessian_on_rosenbrock():
    f = lambda w: (1 - w[0]) ** 2 + 100 * (w[1] - w[0] ** 2) ** 2
    g = lambda w: np.array([-2 * (1 - w[0]) - 400 * w[0] * (w[1] - w[0] ** 2),
                            200 * (w[1] - w[0] ** 2)])
    H = lambda w: np.array([[2 - 400 * (w[1] - 3 * w[0] ** 2), -400 * w[0]],
                            [-400 * w[0], 200.0]])
    w0 = np.array([0.0, 1.0])
    assert np.linalg.eigvalsh(H(w0)).min() < 0  # starts where H is indefinite
    res = Newton(max_iter=100).minimize(Objective.from_functions(f, g, H), w0)
    assert res.converged
    np.testing.assert_allclose(res.x, [1.0, 1.0], atol=1e-8)
    assert is_nonincreasing(res.loss_history)


@pytest.mark.parametrize("nesterov", [False, True])
def test_sgd_with_momentum_approaches_least_squares(rng, nesterov):
    obj, w_star = least_squares(rng)
    opt = SGD(lr=0.01, momentum=0.9, batch_size=20, n_epochs=40, nesterov=nesterov)
    res = opt.minimize(obj, np.zeros(4))
    assert len(res.loss_history) == 41
    assert res.loss_history[-1] < 0.01 * res.loss_history[0]
    np.testing.assert_allclose(res.x, w_star, atol=0.05)


def test_momentum_speeds_up_sgd(rng):
    obj, _ = least_squares(rng)
    plain = SGD(lr=0.002, momentum=0.0, batch_size=50, n_epochs=5).minimize(obj, np.zeros(4))
    heavy = SGD(lr=0.002, momentum=0.9, batch_size=50, n_epochs=5).minimize(obj, np.zeros(4))
    assert heavy.loss_history[-1] < plain.loss_history[-1]


def test_sgd_is_reproducible_with_a_seed(rng):
    obj, _ = least_squares(rng)
    a = SGD(seed=3, n_epochs=3).minimize(obj, np.zeros(4))
    b = SGD(seed=3, n_epochs=3).minimize(obj, np.zeros(4))
    np.testing.assert_array_equal(a.x, b.x)


def test_missing_pieces_raise(rng):
    obj, _ = least_squares(rng)
    with pytest.raises(ValueError):
        Newton().minimize(obj, np.zeros(4))  # no Hessian
    with pytest.raises(ValueError):
        SGD().minimize(Objective(obj.loss, obj.grad), np.zeros(4))  # no n_samples


def test_initial_point_is_not_modified(rng):
    obj, _ = quadratic(rng)
    w0 = np.ones(5)
    for opt in (GradientDescent(max_iter=5), Newton(max_iter=2)):
        opt.minimize(obj, w0)
    np.testing.assert_array_equal(w0, np.ones(5))
