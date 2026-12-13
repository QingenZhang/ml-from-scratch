"""Tests for mlfs/glm/softmax.py."""

import numpy as np
import pytest

from mlfs.core.gradcheck import check_grad, rel_error
from mlfs.core.metrics import accuracy_score
from mlfs.core.numerics import softmax
from mlfs.core.optim import Newton
from mlfs.core.validation import add_intercept
from mlfs.glm.base import nll_objective
from mlfs.glm.logistic import LogisticRegression
from mlfs.glm.softmax import Categorical, SoftmaxRegression

K = 4


def _objective(X, y, alpha=0.0, fit_intercept=True, k=K):
    A = add_intercept(X, fit_intercept)
    Y = Categorical(k).sufficient_stat(y)
    return A, Y, nll_objective(Categorical(k), A, Y, alpha, fit_intercept)


def _sk_C(alpha, n):
    return np.inf if alpha == 0 else 1.0 / (alpha * n)


# ------------------------------------------------------------ 1. gradient check


def test_family_derivatives(rng, jacobian):
    fam = Categorical(K)
    eta = 2 * rng.normal(size=(6, K))
    assert check_grad(lambda e: fam.log_partition(e).sum(), fam.mean, eta)
    C = fam.covariance(eta)
    for i in range(eta.shape[0]):
        J = jacobian(lambda e: fam.mean(e[None, :])[0], eta[i])
        np.testing.assert_allclose(C[i], J, atol=1e-8)


@pytest.mark.parametrize("alpha", [0.0, 0.1])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_loss_gradient_hessian(multi_data, rng, jacobian, alpha, fit_intercept):
    X, y = multi_data
    A, Y, obj = _objective(X, y, alpha, fit_intercept)
    d = A.shape[1]
    theta = 0.3 * rng.normal(size=d * K)
    assert check_grad(obj.loss, obj.grad, theta)
    # notes eq. 2.19 for each class k, negated and averaged, plus the penalty
    Theta = theta.reshape(d, K)
    Phi = softmax(A @ Theta, axis=1)
    mask = np.ones(d)
    if fit_intercept:
        mask[0] = 0
    for k in range(K):
        col = -sum((float(y[i] == k) - Phi[i, k]) * A[i] for i in range(len(y))) / len(y)
        col = col + alpha * mask * Theta[:, k]
        np.testing.assert_allclose(obj.grad(theta).reshape(d, K)[:, k], col, atol=1e-12)
    assert rel_error(obj.hess(theta), jacobian(obj.grad, theta)) < 1e-6


# ------------------------------------------------ 2. agreement with scikit-learn


@pytest.mark.parametrize("alpha", [0.0, 0.01, 1.0])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(multi_data, sk_logistic, alpha, fit_intercept):
    X, y = multi_data
    sk = sk_logistic(C=_sk_C(alpha, len(y)), tol=1e-12, max_iter=10_000,
                     fit_intercept=fit_intercept).fit(X, y)
    for solver in ("newton", "gd"):
        tol = None if solver == "newton" else 1e-9
        m = SoftmaxRegression(solver=solver, alpha=alpha, fit_intercept=fit_intercept,
                              tol=tol).fit(X, y)
        sk_coef = sk.coef_ - sk.coef_.mean(axis=0)  # centred (already, when penalised)
        np.testing.assert_allclose(m.coef_, sk_coef, atol=1e-5)
        if fit_intercept:
            np.testing.assert_allclose(m.intercept_, sk.intercept_ - sk.intercept_.mean(),
                                       atol=1e-5)
        else:
            np.testing.assert_array_equal(m.intercept_, np.zeros(K))
        np.testing.assert_allclose(m.predict_proba(X), sk.predict_proba(X), atol=1e-6)


# ---------------------------------------------------------------- 3. invariants


@pytest.mark.parametrize("alpha", [0.0, 0.01, 1.0])
def test_newton_converges_fast(multi_data, alpha):
    m = SoftmaxRegression(alpha=alpha).fit(*multi_data)
    assert m.converged_ and m.n_iter_ < 10


@pytest.mark.parametrize("solver", ["newton", "gd"])
def test_log_likelihood_never_decreases(multi_data, solver):
    m = SoftmaxRegression(solver=solver, alpha=0.01).fit(*multi_data)
    assert np.all(np.diff(m.loss_history_) <= 0)


@pytest.mark.parametrize("alpha", [0.0, 0.01])
def test_no_drift_along_null_space(multi_data, alpha):
    X, y = multi_data
    m = SoftmaxRegression(alpha=alpha).fit(X, y)
    np.testing.assert_allclose(m.theta_.sum(axis=1), 0.0, atol=1e-12)
    # bypass _store: run the optimiser directly from the centred default start
    A, Y, obj = _objective(X, y, alpha)
    probe = SoftmaxRegression()
    probe.family, probe.fit_intercept = Categorical(K), True
    theta0 = probe._initial_theta(Y, A.shape[1]).ravel()
    res = Newton(tol=1e-8, ridge=SoftmaxRegression._newton_ridge).minimize(obj, theta0)
    np.testing.assert_allclose(res.x.reshape(-1, K).sum(axis=1), 0.0, atol=1e-6)


def test_default_start_zero_intercept_gradient(multi_data):
    X, y = multi_data
    A, Y, obj = _objective(X, y)
    probe = SoftmaxRegression()
    probe.family, probe.fit_intercept = Categorical(K), True
    theta0 = probe._initial_theta(Y, A.shape[1])
    np.testing.assert_allclose(theta0[0].sum(), 0.0, atol=1e-12)
    np.testing.assert_allclose(obj.grad(theta0.ravel()).reshape(-1, K)[0], 0.0, atol=1e-12)


def test_shift_invariance(multi_data, rng):
    X, y = multi_data
    m = SoftmaxRegression(alpha=0.01).fit(X, y)
    P = m.predict_proba(X)
    m.theta_ = m.theta_ + rng.normal(size=(m.theta_.shape[0], 1))
    np.testing.assert_allclose(m.predict_proba(X), P, atol=1e-12)


def test_hessian_null_space(multi_data, rng):
    X, y = multi_data
    A, _, obj = _objective(X, y)
    d = A.shape[1]
    H = obj.hess(0.3 * rng.normal(size=d * K))
    v = rng.normal(size=d)
    np.testing.assert_allclose(H @ np.kron(v, np.ones(K)), 0.0, atol=1e-12)
    assert np.linalg.matrix_rank(H, tol=1e-10) == d * (K - 1)


def test_two_classes_reduce_to_logistic(binary_data):
    X, y = binary_data
    s = SoftmaxRegression().fit(X, y)
    lg = LogisticRegression().fit(X, y)
    np.testing.assert_allclose(s.predict_proba(X)[:, 1], lg.predict_mean(X), atol=1e-8)
    np.testing.assert_allclose(s.coef_[1] - s.coef_[0], lg.coef_, atol=1e-7)


def test_family_identities(rng):
    fam = Categorical(K)
    mu = rng.dirichlet(np.ones(K), size=10)
    np.testing.assert_allclose(fam.mean(fam.link(mu)), mu, atol=1e-12)
    eta = rng.normal(size=(10, K))
    np.testing.assert_allclose(np.exp(eta - fam.log_partition(eta)[:, None]).sum(1), 1.0)
    big = np.array([[1000.0, -1000.0, 0.0, 999.0]])
    assert np.all(np.isfinite(fam.log_partition(big)))
    assert np.all(np.isfinite(fam.mean(big)))
    with pytest.raises(ValueError):
        Categorical(1)


# ----------------------------------------------------------------- 4. behaviour


def test_string_labels_round_trip(multi_data):
    X, y = multi_data
    names = np.array(["d", "c", "b", "a"])[y]
    m = SoftmaxRegression().fit(X, names)
    assert list(m.classes_) == ["a", "b", "c", "d"]
    assert set(m.predict(X)) <= set(m.classes_)
    assert m.score(X, names) == SoftmaxRegression().fit(X, y).score(X, y)


def test_errors(multi_data):
    X, y = multi_data
    with pytest.raises(ValueError):
        SoftmaxRegression().fit(X, np.zeros_like(y))
    m = SoftmaxRegression().fit(X, y)
    with pytest.raises(ValueError):
        m.score(X, np.where(y == 0, 9, y))


def test_prediction_consistency(multi_data):
    X, y = multi_data
    X0, y0 = X.copy(), y.copy()
    m = SoftmaxRegression().fit(X, y)
    P = m.predict_proba(X)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    logP = m.predict_log_proba(X)
    np.testing.assert_allclose(logP, np.log(P), atol=1e-12)
    np.testing.assert_array_equal(m.predict(X), m.classes_[P.argmax(axis=1)])
    assert m.score(X, y) == accuracy_score(y, m.predict(X))
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)


def test_newton_size_cap(rng):
    X = rng.normal(size=(60, 600))   # d * K = 601 * 4 > 2000
    y = np.arange(60) % K
    with pytest.raises(ValueError, match="solver='gd'"):
        SoftmaxRegression().fit(X, y)
    m = SoftmaxRegression(solver="gd", alpha=1.0, max_iter=50).fit(X, y)
    assert m.coef_.shape == (K, 600)
