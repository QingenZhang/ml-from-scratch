import numpy as np
import pytest
from sklearn.kernel_ridge import KernelRidge as SkKernelRidge

from mlfs.core.gradcheck import check_grad
from mlfs.core.kernels import polynomial_kernel
from mlfs.svm.kernel_ridge import KernelRidge, lms_objective

GAMMA, C0 = 0.5, 1.0  # degree-2 polynomial kernel (gamma x.z + c)^2 used for the feature map


def _phi(X, gamma=GAMMA, c=C0):
    """The notes' feature map of (gamma x.z + c)^2 (5.4): gamma x_i x_j, sqrt(2 c gamma) x_i, c."""
    n, p = X.shape
    quad = gamma * (X[:, :, None] * X[:, None, :]).reshape(n, p * p)
    return np.column_stack([quad, np.sqrt(2 * c * gamma) * X, c * np.ones(n)])


@pytest.fixture
def sine_data(rng):
    X = rng.uniform(-3, 3, size=(80, 1))
    y = np.sin(X[:, 0]) + 0.1 * rng.normal(size=80)
    return X, y


@pytest.fixture
def small_reg(rng):
    X = rng.normal(size=(40, 3))
    y = X @ rng.normal(size=3) + 0.5 * X[:, 0] ** 2 + 0.1 * rng.normal(size=40)
    return X, y


def test_feature_map_reproduces_the_kernel(small_reg):
    X, _ = small_reg
    Phi = _phi(X)
    np.testing.assert_allclose(Phi @ Phi.T, polynomial_kernel(X, degree=2, gamma=GAMMA, coef0=C0),
                               atol=1e-10)


# ------------------------------------------------------- gradient check


@pytest.mark.parametrize("lam", [0.0, 0.5])
def test_lms_step_is_the_theta_gradient(rng, small_reg, lam):
    """beta-coordinates of the LMS step, mapped by Phi^T, equal grad_theta J(theta) / n."""
    X, y = small_reg
    n = len(y)
    Phi = _phi(X)
    K = Phi @ Phi.T
    beta = 0.1 * rng.normal(size=n)

    def J(theta):
        r = y - Phi @ theta
        return (0.5 * r @ r + 0.5 * lam * theta @ theta) / n

    step = (K @ beta + lam * beta - y) / n  # the notes' update direction, with a ridge
    theta = Phi.T @ beta
    assert check_grad(J, lambda t: Phi.T @ step, theta, tol=1e-7)

    obj = lms_objective(K, y, lam)
    np.testing.assert_allclose(obj.grad(beta, None), step, atol=1e-12)
    assert obj.loss(beta, None) == pytest.approx(J(theta))


# ---------------------------------------------------- scikit-learn


@pytest.mark.parametrize("kernel,params", [
    ("linear", {}),
    ("poly", {"degree": 3, "gamma": 0.4, "coef0": 1.0}),
    ("rbf", {"gamma": 0.7}),
])
@pytest.mark.parametrize("alpha", [0.1, 1.0])
def test_matches_sklearn(sine_data, small_reg, kernel, params, alpha):
    X, y = small_reg if kernel != "rbf" else sine_data
    ours = KernelRidge(alpha=alpha, kernel=kernel, **params).fit(X, y)
    sk = SkKernelRidge(alpha=alpha, kernel=kernel, **params).fit(X, y)
    np.testing.assert_allclose(ours.dual_coef_, sk.dual_coef_, rtol=1e-8, atol=1e-8)
    X_new = X[:10] + 0.05
    np.testing.assert_allclose(ours.predict(X_new), sk.predict(X_new), atol=1e-8)


# ------------------------------------------------------------ invariants


@pytest.mark.parametrize("alpha", [0.1, 2.0])
def test_kernel_model_is_ridge_on_explicit_features(small_reg, alpha):
    from mlfs.linear.ridge import Ridge  # test-time import only

    X, y = small_reg
    ours = KernelRidge(alpha=alpha, kernel="poly", degree=2, gamma=GAMMA, coef0=C0).fit(X, y)
    ridge = Ridge(alpha=alpha, fit_intercept=False).fit(_phi(X), y)
    X_new = X[:15] * 1.1
    np.testing.assert_allclose(ours.predict(X_new), ridge.predict(_phi(X_new)), atol=1e-8)


def test_lms_reaches_the_closed_form(sine_data):
    X, y = sine_data
    closed = KernelRidge(alpha=0.5, gamma=0.7).fit(X, y)
    lms = KernelRidge(alpha=0.5, gamma=0.7, solver="lms", max_iter=20_000, tol=1e-12).fit(X, y)
    rel = np.linalg.norm(lms.dual_coef_ - closed.dual_coef_) / np.linalg.norm(closed.dual_coef_)
    assert rel < 1e-6
    assert np.all(np.diff(lms.loss_history_) <= 1e-15)


def test_lms_without_ridge_is_the_notes_update(sine_data):
    """lambda = 0: beta <- beta + alpha (y - K beta) (5.11); the residual falls monotonically."""
    X, y = sine_data
    m = KernelRidge(alpha=0.0, gamma=0.7, solver="lms", max_iter=200).fit(X, y)
    h = m.loss_history_
    assert h[0] == pytest.approx(0.5 * y @ y / len(y))
    assert np.all(np.diff(h) <= 1e-15)
    assert h[-1] < 0.1 * h[0]


# ------------------------------------------------------------ behaviour


def test_singular_gram_without_ridge_raises(small_reg):
    X, y = small_reg  # linear kernel: rank 3 < n
    with pytest.raises(ValueError, match="alpha"):
        KernelRidge(alpha=0.0, kernel="linear").fit(X, y)
    KernelRidge(alpha=0.0, kernel="linear", solver="lms", max_iter=50).fit(X, y)


def test_bad_arguments_raise():
    with pytest.raises(ValueError):
        KernelRidge(alpha=-1.0)
    with pytest.raises(ValueError):
        KernelRidge(kernel="sigmoid")
    with pytest.raises(ValueError):
        KernelRidge(solver="sgd")


def test_callable_kernel_and_inputs_untouched(small_reg):
    X, y = small_reg
    X0, y0 = X.copy(), y.copy()
    m = KernelRidge(alpha=1.0, kernel=lambda A, B=None: A @ (A if B is None else B).T).fit(X, y)
    ref = KernelRidge(alpha=1.0, kernel="linear").fit(X, y)
    np.testing.assert_allclose(m.predict(X), ref.predict(X))
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
    assert m.score(X, y) > 0.5


def test_unfitted_raises():
    with pytest.raises(RuntimeError):
        KernelRidge().predict(np.zeros((2, 2)))
