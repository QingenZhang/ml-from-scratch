import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.discriminant_analysis import (LinearDiscriminantAnalysis,
                                           QuadraticDiscriminantAnalysis)

from mlfs.core.numerics import sigmoid
from mlfs.generative.gda import LDA, QDA


# ------------------------------------------------------------- helpers


def _softmax(w):
    e = np.exp(w - w.max())
    return e / e.sum()


def _sym(p, i, j):
    E = np.zeros((p, p))
    E[i, j] = E[j, i] = 1.0
    return E


def _mean_loglik(X, y, means, covs, priors):
    """l / n from scipy's density: independent of the model's own code."""
    total = 0.0
    for k in range(len(priors)):
        rows = y == k
        total += multivariate_normal.logpdf(X[rows], means[k], covs[k]).sum()
        total += rows.sum() * np.log(priors[k])
    return total / len(y)


def _stationarity_gradient(X, y, means, covs, priors, jacobian):
    """Numerical gradient of l / n in the means, each covariance entry and the prior logits."""
    K, p = means.shape
    grads = []
    for k in range(K):
        def f_mu(v, k=k):
            M = means.copy()
            M[k] = v
            return _mean_loglik(X, y, M, covs, priors)
        grads.append(jacobian(f_mu, means[k]))
    shared = covs[0] is covs[-1]
    for k in range(1 if shared else K):
        for i in range(p):
            for j in range(i, p):
                def f_cov(t, k=k, i=i, j=j):
                    E = t[0] * _sym(p, i, j)
                    C = [c + E for c in covs] if shared else [
                        c + E if m == k else c for m, c in enumerate(covs)]
                    return _mean_loglik(X, y, means, C, priors)
                grads.append(jacobian(f_cov, np.zeros(1)))
    w0 = np.log(priors)
    grads.append(jacobian(lambda w: _mean_loglik(X, y, means, covs, _softmax(w)), w0))
    return np.concatenate([np.ravel(g) for g in grads])


def _affine_residual(X, f):
    """Largest residual of the least-squares affine fit of f(X)."""
    A = np.column_stack([np.ones(len(X)), X])
    coef = np.linalg.lstsq(A, f, rcond=None)[0]
    return np.max(np.abs(A @ coef - f))


def _equal_cov_data(rng, n_per=100, p=3, K=3):
    """Classes whose sample covariances (MLE) are all exactly A A^T."""
    A = rng.normal(size=(p, p))
    X, y = [], []
    for k in range(K):
        Z = rng.normal(size=(n_per, p))
        Z -= Z.mean(axis=0)
        L = np.linalg.cholesky(Z.T @ Z / n_per)
        Z = np.linalg.solve(L, Z.T).T  # sample covariance exactly I
        X.append(Z @ A.T + 3.0 * rng.normal(size=p))
        y.append(np.full(n_per, k))
    return np.vstack(X), np.concatenate(y)


# ------------------------------------------------- 1. stationarity of the MLE


def test_lda_mle_is_stationary(gauss2_data, jacobian):
    X, y = gauss2_data
    m = LDA().fit(X, y)
    covs = [m.covariance_] * 2  # the same object: shared
    g = _stationarity_gradient(X, y, m.means_, covs, m.priors_, jacobian)
    assert np.max(np.abs(g)) < 1e-7


def test_qda_mle_is_stationary(gauss3_data, jacobian):
    X, y = gauss3_data
    m = QDA().fit(X, y)
    covs = [c.copy() for c in m.covariance_]
    g = _stationarity_gradient(X, y, m.means_, covs, m.priors_, jacobian)
    assert np.max(np.abs(g)) < 1e-7


def test_lda_mle_is_a_maximum(gauss2_data, rng):
    X, y = gauss2_data
    m = LDA().fit(X, y)
    best = m.log_likelihood(X, y)
    assert best == pytest.approx(_mean_loglik(X, y, m.means_, [m.covariance_] * 2, m.priors_))
    for _ in range(5):
        E = 0.01 * rng.normal(size=m.covariance_.shape)
        worse = _mean_loglik(X, y, m.means_ + 0.01 * rng.normal(size=m.means_.shape),
                             [m.covariance_ + E @ E.T] * 2, m.priors_)
        assert worse < best


# -------------------------------------------------- 2. agreement with sklearn


@pytest.mark.parametrize("data", ["gauss2_data", "gauss3_data"])
@pytest.mark.parametrize("shrinkage", [None, 0.3])
def test_lda_matches_sklearn(data, shrinkage, request):
    X, y = request.getfixturevalue(data)
    m = LDA(shrinkage=shrinkage).fit(X, y)
    sk = LinearDiscriminantAnalysis(solver="lsqr", shrinkage=shrinkage,
                                    store_covariance=True).fit(X, y)
    tol = dict(rtol=0, atol=1e-10)
    np.testing.assert_allclose(m.priors_, sk.priors_, **tol)
    np.testing.assert_allclose(m.means_, sk.means_, **tol)
    np.testing.assert_allclose(m.covariance_, sk.covariance_, **tol)
    np.testing.assert_allclose(m.coef_[1] - m.coef_[0] if m.coef_.shape[0] == 2 else m.coef_,
                               sk.coef_[0] if m.coef_.shape[0] == 2 else sk.coef_, **tol)
    np.testing.assert_allclose(m.decision_function(X), sk.decision_function(X), **tol)
    np.testing.assert_allclose(m.predict_proba(X), sk.predict_proba(X), **tol)
    np.testing.assert_array_equal(m.predict(X), sk.predict(X))


@pytest.mark.parametrize("reg_param", [0.0, 0.1])
def test_qda_matches_sklearn(gauss3_data, reg_param, sk_qda_is_mle):
    if not sk_qda_is_mle:
        pytest.skip("this scikit-learn's QDA divides Sigma_k by n_k - 1, not the MLE's n_k")
    X, y = gauss3_data
    m = QDA(reg_param=reg_param).fit(X, y)
    sk = QuadraticDiscriminantAnalysis(reg_param=reg_param).fit(X, y)
    np.testing.assert_allclose(m.means_, sk.means_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(m.priors_, sk.priors_, rtol=0, atol=1e-12)
    np.testing.assert_allclose(m.predict_proba(X), sk.predict_proba(X), rtol=0, atol=1e-10)
    np.testing.assert_allclose(m.predict_log_proba(X), sk.predict_log_proba(X),
                               rtol=0, atol=1e-10)


@pytest.mark.parametrize("model", [LDA, QDA])
def test_joint_log_likelihood_matches_scipy(model, gauss3_data):
    X, y = gauss3_data
    m = model().fit(X, y)
    covs = m.covariance_ if m.covariance_.ndim == 3 else [m.covariance_] * 3
    expected = np.column_stack([
        multivariate_normal.logpdf(X, m.means_[k], covs[k]) + np.log(m.priors_[k])
        for k in range(3)])
    np.testing.assert_allclose(m.predict_joint_log_proba(X), expected, rtol=0, atol=1e-10)


# ----------------------------------------------------------- 3. invariants


def test_lda_boundary_is_linear_and_logistic(gauss2_data, rng):
    X, y = gauss2_data
    m = LDA().fit(X, y)
    Z = 3.0 * rng.normal(size=(200, X.shape[1]))
    assert _affine_residual(Z, m.decision_function(Z)) < 1e-10
    np.testing.assert_allclose(m.predict_proba(Z)[:, 1], sigmoid(m.decision_function(Z)),
                               rtol=1e-10, atol=1e-14)
    theta = np.linalg.solve(m.covariance_, m.means_[1] - m.means_[0])  # notes 4.1.3
    np.testing.assert_allclose(m.coef_[1] - m.coef_[0], theta, rtol=1e-10)


def test_qda_boundary_is_not_linear(gauss3_data, rng):
    X, y = gauss3_data
    m = QDA().fit(X, y)
    Z = 3.0 * rng.normal(size=(200, X.shape[1]))
    jll = m.predict_joint_log_proba(Z)
    assert _affine_residual(Z, jll[:, 1] - jll[:, 0]) > 0.1


def test_qda_with_equal_covariances_is_lda(rng):
    X, y = _equal_cov_data(rng)
    lda, qda = LDA().fit(X, y), QDA().fit(X, y)
    for k in range(3):
        np.testing.assert_allclose(qda.covariance_[k], lda.covariance_, atol=1e-12)
    np.testing.assert_allclose(qda.predict_proba(X), lda.predict_proba(X), atol=1e-8)


def test_gda_implies_logistic_regression(rng):
    """Notes 4.1.3: with Gaussian classes and a shared Sigma, p(y|x) is logistic."""
    from mlfs.glm.logistic import LogisticRegression

    n, p = 20_000, 4
    A = rng.normal(size=(p, p))
    cov = A @ A.T / p + 0.5 * np.eye(p)
    means = rng.normal(size=(2, p))
    y = rng.integers(0, 2, n)
    X = means[y] + rng.multivariate_normal(np.zeros(p), cov, size=n)
    gda = LDA().fit(X, y)
    logit = LogisticRegression().fit(X, y)
    np.testing.assert_allclose(gda.coef_[1] - gda.coef_[0], logit.coef_, atol=0.1)
    assert gda.intercept_[1] - gda.intercept_[0] == pytest.approx(logit.intercept_, abs=0.1)


def test_full_shrinkage_is_scaled_identity(gauss2_data):
    X, y = gauss2_data
    S = LDA().fit(X, y).covariance_
    m = LDA(shrinkage=1.0).fit(X, y)
    np.testing.assert_allclose(m.covariance_, np.trace(S) / S.shape[0] * np.eye(S.shape[0]),
                               rtol=1e-14)


@pytest.mark.parametrize("model", [LDA, QDA])
def test_translation_shifts_means_only(model, gauss3_data):
    X, y = gauss3_data
    shift = np.array([5.0, -3.0, 0.5, 100.0])
    a, b = model().fit(X, y), model().fit(X + shift, y)
    np.testing.assert_allclose(b.means_, a.means_ + shift, atol=1e-10)
    np.testing.assert_allclose(b.covariance_, a.covariance_, atol=1e-9)
    np.testing.assert_allclose(b.predict_proba(X + shift), a.predict_proba(X), atol=1e-9)


# ------------------------------------------------------------ 4. behaviour


def test_singular_covariances_raise_and_regularisation_fixes(rng):
    X = rng.normal(size=(60, 3))
    X = np.column_stack([X, X[:, 0]])  # a duplicated feature
    y = rng.integers(0, 2, 60)
    with pytest.raises(ValueError, match="shrinkage"):
        LDA().fit(X, y)
    assert LDA(shrinkage=0.1).fit(X, y).score(X, y) > 0.3
    with pytest.raises(ValueError, match="reg_param"):
        QDA().fit(X, y)
    X = rng.normal(size=(30, 4))
    y = np.array([0] * 4 + [1] * 26)  # class 0 has p = 4 examples
    with pytest.raises(ValueError, match="class 0.*reg_param"):
        QDA().fit(X, y)
    QDA(reg_param=0.1).fit(X, y)


@pytest.mark.parametrize("bad", [-0.1, 1.5])
def test_knobs_outside_unit_interval_raise(bad):
    with pytest.raises(ValueError):
        LDA(shrinkage=bad)
    with pytest.raises(ValueError):
        QDA(reg_param=bad)


@pytest.mark.parametrize("model", [LDA, QDA])
def test_string_labels_and_inputs_untouched(model, gauss3_data):
    X, y = gauss3_data
    labels = np.array(["a", "b", "c"])[y]
    X0 = X.copy()
    m = model().fit(X, labels)
    np.testing.assert_array_equal(X, X0)
    assert set(m.predict(X)) <= {"a", "b", "c"}
    assert m.score(X, labels) > 0.8
    assert m.decision_function(X).shape == (len(X), 3)
