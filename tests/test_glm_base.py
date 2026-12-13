"""Tests for mlfs/glm/base.py, using test-only Gaussian families (OLS is a GLM, notes 3.2.1)."""

import numpy as np
import pytest
from sklearn.linear_model import Ridge as SkRidge

from mlfs.core.gradcheck import check_grad, rel_error
from mlfs.core.optim import Newton
from mlfs.core.validation import add_intercept
from mlfs.glm.base import GLM, ExponentialFamily, nll_objective


class Gaussian(ExponentialFamily):
    """N(eta, 1): a = eta^2/2, T(y) = y, b(y) = exp(-y^2/2)/sqrt(2 pi)."""

    n_outputs = 1

    def sufficient_stat(self, y):
        return np.asarray(y, dtype=float)[:, None]

    def log_partition(self, eta):
        return 0.5 * eta[:, 0] ** 2

    def mean(self, eta):
        return np.asarray(eta, dtype=float).copy()

    def covariance(self, eta):
        return np.ones((eta.shape[0], 1, 1))

    def link(self, mu):
        return np.asarray(mu, dtype=float).copy()

    def log_base_measure(self, y):
        y = np.asarray(y, dtype=float)
        return -0.5 * y ** 2 - 0.5 * np.log(2 * np.pi)


S = np.array([[2.0, 0.6], [0.6, 1.0]])


class CorrelatedGaussian(ExponentialFamily):
    """m = 2 with a(eta) = eta^T S eta / 2, so Cov = S has off-diagonal entries."""

    n_outputs = 2

    def sufficient_stat(self, y):
        return np.asarray(y, dtype=float)

    def log_partition(self, eta):
        return 0.5 * np.einsum("ik,kq,iq->i", eta, S, eta)

    def mean(self, eta):
        return eta @ S

    def covariance(self, eta):
        return np.broadcast_to(S, (eta.shape[0], 2, 2)).copy()

    def link(self, mu):
        return np.linalg.solve(S, np.asarray(mu, dtype=float).T).T

    def log_base_measure(self, y):
        return np.zeros(len(y))


class GaussianGLM(GLM):
    def _targets(self, y, fitting):
        y = np.array(y, dtype=float)
        if y.ndim != 1:
            raise ValueError("y must be 1-d")
        return y

    def _make_family(self):
        return Gaussian()


class SmallCapGLM(GaussianGLM):
    _max_newton_size = 4


FAMILIES = [(Gaussian(), 1), (CorrelatedGaussian(), 2)]


def _problem(rng, m, fit_intercept, n=40, p=3):
    X = rng.normal(size=(n, p))
    A = add_intercept(X, fit_intercept)
    T = rng.normal(size=(n, m))
    theta = rng.normal(size=A.shape[1] * m)
    return A, T, theta


# ------------------------------------------------------------ 1. gradient check


@pytest.mark.parametrize("family,m", FAMILIES)
@pytest.mark.parametrize("alpha", [0.0, 0.3])
@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("idx", [None, np.arange(5, 25)])
def test_grad_and_hessian(rng, jacobian, family, m, alpha, fit_intercept, idx):
    A, T, theta = _problem(rng, m, fit_intercept)
    obj = nll_objective(family, A, T, alpha, fit_intercept)
    assert check_grad(lambda t: obj.loss(t, idx), lambda t: obj.grad(t, idx), theta)
    H_num = jacobian(lambda t: obj.grad(t, idx), theta)
    assert rel_error(obj.hess(theta, idx), H_num) < 1e-6


# ------------------------------------------------ 2. agreement with closed form


@pytest.mark.parametrize("fit_intercept", [True, False])
@pytest.mark.parametrize("solver", ["newton", "gd"])
def test_matches_least_squares(reg_data, fit_intercept, solver):
    X, y, _ = reg_data
    A = add_intercept(X, fit_intercept)
    beta = np.linalg.lstsq(A, y, rcond=None)[0]
    m = GaussianGLM(solver=solver, fit_intercept=fit_intercept, tol=1e-10).fit(X, y)
    coef = beta[1:] if fit_intercept else beta
    np.testing.assert_allclose(m.coef_, coef, atol=1e-6)
    if fit_intercept:
        assert m.intercept_ == pytest.approx(beta[0], abs=1e-6)
    else:
        assert m.intercept_ == 0.0
        assert m.coef_.shape == (X.shape[1],)
    if solver == "newton":
        assert m.n_iter_ == 1  # quadratic loss: one full Newton step


def test_penalised_matches_ridge_and_intercept_unpenalised(reg_data):
    X, y, _ = reg_data
    alpha, n = 0.5, len(y)
    m = GaussianGLM(alpha=alpha).fit(X, y)
    sk = SkRidge(alpha=alpha * n).fit(X, y)  # Ridge's loss is a sum
    np.testing.assert_allclose(m.coef_, sk.coef_, atol=1e-6)
    assert m.intercept_ == pytest.approx(sk.intercept_, abs=1e-6)


# ---------------------------------------------------------------- 3. invariants


@pytest.mark.parametrize("solver", ["newton", "gd"])
def test_loss_history_non_increasing(reg_data, solver):
    X, y, _ = reg_data
    m = GaussianGLM(solver=solver, alpha=0.1).fit(X, y)
    assert np.all(np.diff(m.loss_history_) <= 0)


@pytest.mark.parametrize("family,m", FAMILIES)
def test_hessian_symmetric_psd(rng, family, m):
    A, T, theta = _problem(rng, m, True)
    H = nll_objective(family, A, T).hess(theta)
    np.testing.assert_allclose(H, H.T, atol=1e-12)
    assert np.linalg.eigvalsh(H).min() >= -1e-12


@pytest.mark.parametrize("family,m", FAMILIES)
def test_default_start_is_intercept_only_mle(rng, family, m):
    A, T, _ = _problem(rng, m, True)
    model = GaussianGLM()
    model.family = family
    Theta0 = model._initial_theta(T, A.shape[1])
    G = nll_objective(family, A, T).grad(Theta0.ravel()).reshape(-1, m)
    np.testing.assert_allclose(G[0], 0.0, atol=1e-12)


def test_log_likelihood_at_fit(reg_data):
    X, y, _ = reg_data
    m = GaussianGLM().fit(X, y)
    expected = -m.loss_history_[-1] + np.mean(Gaussian().log_base_measure(y))
    assert m.log_likelihood(X, y) == pytest.approx(expected, abs=1e-12)


# ------------------------------------------------------- 4. behaviour and errors


def test_bad_input_raises(reg_data):
    X, y, _ = reg_data
    Xnan = X.copy()
    Xnan[0, 0] = np.nan
    with pytest.raises(ValueError):
        GaussianGLM().fit(Xnan, y)
    m = GaussianGLM().fit(X, y)
    with pytest.raises(ValueError):
        m.predict_mean(Xnan)
    with pytest.raises(ValueError):
        m.predict_mean(X[:, :3])
    with pytest.raises(ValueError):
        GaussianGLM(solver="sgd")
    with pytest.raises(ValueError):
        GaussianGLM(alpha=-1.0)
    with pytest.raises(ValueError):
        nll_objective(Gaussian(), add_intercept(X), y[:, None], alpha=-1.0)
    with pytest.raises(ValueError):
        GaussianGLM().fit(X, y, theta0=np.zeros(3))
    with pytest.raises(ValueError):
        GaussianGLM().fit(X, y[:-1])


def test_predict_before_fit_raises(reg_data):
    X, _, _ = reg_data
    for method in ("decision_function", "predict_mean"):
        with pytest.raises(RuntimeError):
            getattr(GaussianGLM(), method)(X)


def test_inputs_not_modified(reg_data):
    X, y, _ = reg_data
    X0, y0 = X.copy(), y.copy()
    GaussianGLM().fit(X, y)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)


def test_newton_size_cap(reg_data, monkeypatch):
    X, y, _ = reg_data  # d * m = 6 > 4
    calls = []
    monkeypatch.setattr(Newton, "minimize", lambda *a, **k: calls.append(1))
    with pytest.raises(ValueError, match="solver='gd'"):
        SmallCapGLM(solver="newton").fit(X, y)
    assert not calls  # refused before any Hessian was built
    monkeypatch.undo()
    m = SmallCapGLM(solver="gd").fit(X, y)
    assert m.converged_
