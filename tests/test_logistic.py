"""Tests for mlfs/glm/logistic.py."""

import numpy as np
import pytest

from mlfs.core.gradcheck import check_grad, rel_error
from mlfs.core.metrics import accuracy_score
from mlfs.core.numerics import sigmoid
from mlfs.core.optim import Newton
from mlfs.core.validation import add_intercept
from mlfs.glm.base import nll_objective
from mlfs.glm.logistic import Bernoulli, LogisticRegression

ALPHAS = [0.0, 0.01, 1.0]


def _objective(X, y, alpha=0.0, fit_intercept=True):
    A = add_intercept(X, fit_intercept)
    return A, nll_objective(Bernoulli(), A, y[:, None].astype(float), alpha, fit_intercept)


# ------------------------------------------------------------ 1. gradient check


def test_family_derivatives(rng, jacobian):
    fam = Bernoulli()
    eta = rng.normal(size=(7, 1)) * 3
    assert check_grad(lambda e: fam.log_partition(e).sum(), fam.mean, eta)
    J = jacobian(lambda e: fam.mean(e[:, None])[:, 0], eta[:, 0])
    np.testing.assert_allclose(np.diag(J), fam.covariance(eta)[:, 0, 0], atol=1e-8)


@pytest.mark.parametrize("alpha", [0.0, 0.1])
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_loss_gradient_is_notes_eq_2_2(binary_data, rng, alpha, fit_intercept):
    X, y = binary_data
    A, obj = _objective(X, y, alpha, fit_intercept)
    theta = 0.3 * rng.normal(size=A.shape[1])
    assert check_grad(obj.loss, obj.grad, theta)
    # notes eq. 2.2, summed, negated, averaged: -sum (y - h(x)) x / n
    direct = -A.T @ (y - sigmoid(A @ theta)) / len(y)
    penalty = alpha * theta * (np.arange(A.shape[1]) > 0 if fit_intercept else 1.0)
    np.testing.assert_allclose(obj.grad(theta), direct + penalty, atol=1e-14)


def test_gd_step_is_notes_gradient_ascent(binary_data, rng):
    X, y = binary_data
    n, lr = len(y), 2.0
    theta0 = 0.1 * rng.normal(size=X.shape[1] + 1)
    m = LogisticRegression(solver="gd", lr=lr, line_search=False, max_iter=1,
                           tol=0.0).fit(X, y, theta0=theta0)
    A = add_intercept(X)
    grad_ell = A.T @ (y - sigmoid(A @ theta0))   # gradient of the summed log-likelihood
    np.testing.assert_allclose(m.theta_[:, 0], theta0 + (lr / n) * grad_ell, atol=1e-12)


# ------------------------------------------------ 2. agreement with scikit-learn


@pytest.mark.parametrize("alpha", ALPHAS)
@pytest.mark.parametrize("fit_intercept", [True, False])
def test_matches_sklearn(binary_data, sk_logistic, alpha, fit_intercept):
    X, y = binary_data
    n = len(y)
    C = np.inf if alpha == 0 else 1.0 / (alpha * n)
    sk = sk_logistic(C=C, solver="newton-cholesky", tol=1e-12,
                     fit_intercept=fit_intercept).fit(X, y)
    for solver, atol in [("newton", 1e-6), ("gd", 1e-5)]:
        tol = None if solver == "newton" else 1e-9
        m = LogisticRegression(solver=solver, alpha=alpha, fit_intercept=fit_intercept,
                               tol=tol).fit(X, y)
        np.testing.assert_allclose(m.coef_, sk.coef_[0], atol=atol)
        assert m.intercept_ == pytest.approx(float(sk.intercept_[0]), abs=atol)
        if solver == "newton":
            np.testing.assert_allclose(m.predict_proba(X), sk.predict_proba(X), atol=1e-8)


# ---------------------------------------------------------------- 3. invariants


@pytest.mark.parametrize("alpha", ALPHAS)
def test_newton_converges_fast(binary_data, alpha):
    m = LogisticRegression(alpha=alpha).fit(*binary_data)
    assert m.converged_ and m.n_iter_ < 10


@pytest.mark.parametrize("solver", ["newton", "gd"])
def test_log_likelihood_never_decreases(binary_data, solver):
    m = LogisticRegression(solver=solver).fit(*binary_data)
    assert np.all(np.diff(m.loss_history_) <= 0)


def test_fixed_step_below_2_over_L_descends(binary_data):
    X, y = binary_data
    A = add_intercept(X)
    L = np.linalg.eigvalsh(A.T @ A).max() / (4 * len(y))
    m = LogisticRegression(solver="gd", lr=1.9 / L, line_search=False,
                           max_iter=2000).fit(X, y)
    assert np.all(np.diff(m.loss_history_) <= 1e-15)


def test_newton_step_is_irls(binary_data, rng):
    X, y = binary_data
    A, obj = _objective(X, y)
    theta = 0.3 * rng.normal(size=A.shape[1])
    step = Newton(max_iter=1, line_search=False, tol=0.0).minimize(obj, theta).x
    mu = sigmoid(A @ theta)
    w = mu * (1 - mu)
    z = A @ theta + (y - mu) / w
    wls = np.linalg.solve(A.T @ (w[:, None] * A), A.T @ (w * z))
    np.testing.assert_allclose(step, wls, atol=1e-10)


def test_newton_needs_far_fewer_iterations_than_gd(binary_data):
    newton = LogisticRegression().fit(*binary_data)
    gd = LogisticRegression(solver="gd").fit(*binary_data)
    assert newton.n_iter_ < gd.n_iter_ / 10


def test_default_start_zero_intercept_gradient(binary_data):
    X, y = binary_data
    m = LogisticRegression()
    m.family = Bernoulli()
    A, obj = _objective(X, y)
    T = y[:, None].astype(float)
    theta0 = m._initial_theta(T, A.shape[1])
    assert theta0[0, 0] == pytest.approx(np.log(y.mean() / (1 - y.mean())))
    assert abs(obj.grad(theta0.ravel())[0]) < 1e-12


def test_family_identities():
    fam = Bernoulli()
    eta = np.linspace(-30, 30, 61)[:, None]
    err = np.abs(fam.link(fam.mean(eta)) - eta)[:, 0]
    # For eta > 0, mu = 1 - e^-eta is stored with absolute error ~eps, so the
    # round trip can only be as good as eps * e^eta: a float64 limit, not a bug.
    small = eta[:, 0] <= 5
    assert err[small].max() < 1e-10
    assert np.all(err[~small] <= 1e-10 + 4 * np.finfo(float).eps * np.exp(eta[~small, 0]))
    total = sum(np.exp(fam.log_base_measure(np.full(61, yv)) + eta[:, 0] * yv
                       - fam.log_partition(eta)) for yv in (0, 1))
    np.testing.assert_allclose(total, 1.0, atol=1e-12)
    big = fam.log_partition(np.array([[1000.0], [-1000.0]]))
    assert np.all(np.isfinite(big))
    np.testing.assert_allclose(big, [1000.0, 0.0], atol=1e-12)


def test_separable_data_coefficients_keep_growing(rng):
    X = rng.normal(size=(100, 2))
    y = (X[:, 0] + X[:, 1] > 0).astype(int)
    norms = [np.linalg.norm(LogisticRegression(solver="gd", max_iter=k, tol=0.0)
                            .fit(X, y).coef_) for k in (100, 1000, 10_000)]
    assert norms[0] < norms[1] < norms[2]


# ----------------------------------------------------------------- 4. behaviour


def test_string_labels_and_classes(binary_data):
    X, y = binary_data
    labels = np.array(["spam", "ham"])[y]   # sorted: ham < spam
    m = LogisticRegression().fit(X, labels)
    assert list(m.classes_) == ["ham", "spam"]
    assert set(m.predict(X)) <= {"ham", "spam"}
    ref = LogisticRegression().fit(X, 1 - y)  # "spam" is y == 0, now the positive class
    np.testing.assert_allclose(m.coef_, ref.coef_, atol=1e-12)


def test_wrong_number_of_classes(binary_data):
    X, y = binary_data
    with pytest.raises(ValueError):
        LogisticRegression().fit(X, np.zeros_like(y))
    with pytest.raises(ValueError):
        LogisticRegression().fit(X, np.arange(len(y)) % 3)


def test_unseen_label_in_score(binary_data):
    X, y = binary_data
    m = LogisticRegression().fit(X, y)
    with pytest.raises(ValueError):
        m.score(X, np.where(y == 1, 2, 0))


def test_prediction_consistency(binary_data):
    X, y = binary_data
    X0, y0 = X.copy(), y.copy()
    m = LogisticRegression().fit(X, y)
    P = m.predict_proba(X)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    np.testing.assert_array_equal(m.predict(X), (P[:, 1] > 0.5).astype(int))
    assert m.score(X, y) == accuracy_score(y, m.predict(X))
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
