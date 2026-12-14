import itertools
import warnings

import numpy as np
import pytest
from scipy.stats import multivariate_normal
from sklearn.mixture import GaussianMixture as SkGMM

from mlfs.mixture.gmm import (GaussianMixture, e_step, elbo, em, init_params, log_gaussian,
                              m_step)


def _sk_from(X, start, max_iter):
    w, m, c = start
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # ConvergenceWarning: tol = 0 never converges
        return SkGMM(len(w), weights_init=w, means_init=m, precisions_init=np.linalg.inv(c),
                     tol=0, max_iter=max_iter).fit(X)


def _non_decreasing(h, rtol):
    return np.all(np.diff(h) >= -rtol * np.abs(h[:-1]))


@pytest.fixture
def overlap4(rng):
    centres = 2.0 * rng.normal(size=(4, 4))
    z = rng.integers(0, 4, 400)
    return centres[z] + rng.normal(size=(400, 4))


# ------------------------------------------------- agreement with scikit-learn


@pytest.mark.parametrize("max_iter", [1, 5, 50])
@pytest.mark.parametrize("seed", [0, 1])
def test_matches_sklearn_from_same_start(gmm3, overlap4, max_iter, seed):
    for X, k in ((gmm3[0], 3), (overlap4, 4)):
        start = init_params(X, k, "k-means++", rng=seed)
        ours = GaussianMixture(k, init=start, tol=0, max_iter=max_iter).fit(X)
        ref = _sk_from(X, start, max_iter)
        np.testing.assert_allclose(ours.weights_, ref.weights_, rtol=1e-8)
        np.testing.assert_allclose(ours.means_, ref.means_, rtol=1e-8, atol=1e-10)
        np.testing.assert_allclose(ours.covariances_, ref.covariances_, rtol=1e-8, atol=1e-10)
        assert ours.score(X) == pytest.approx(ref.score(X), abs=1e-10)
        np.testing.assert_allclose(ours.predict_proba(X), ref.predict_proba(X), atol=1e-8)
        assert ours.n_iter_ == max_iter


def test_log_gaussian_matches_scipy(gmm3, rng):
    X, _, (_, means, covs) = gmm3
    L = log_gaussian(X, means, covs)
    for j in range(3):
        np.testing.assert_allclose(L[:, j], multivariate_normal.logpdf(X, means[j], covs[j]),
                                   rtol=1e-10, atol=1e-10)


# ----------------------------------------------- EM never decreases l (11.13)


@pytest.mark.parametrize("reg_covar, rtol", [(0.0, 1e-12), (1e-6, 1e-9)])
@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("seed", range(4))
def test_history_never_decreases(gmm3, overlap4, reg_covar, rtol, init, seed):
    for X, k in ((gmm3[0], 3), (overlap4, 4)):
        m = GaussianMixture(k, init=init, tol=1e-8, max_iter=300, reg_covar=reg_covar,
                            seed=seed).fit(X)
        assert _non_decreasing(m.log_likelihood_history_, rtol)
        assert m.lower_bound_ == pytest.approx(m.score(X), abs=1e-12)


def test_elbo_chain(gmm3):
    X = gmm3[0]
    theta = init_params(X, 3, "random", rng=0)
    for _ in range(15):
        log_resp, ll = e_step(X, *theta)
        Q = np.exp(log_resp)
        assert elbo(X, Q, *theta) == pytest.approx(ll, abs=1e-10)  # tight at the posterior
        new = m_step(X, Q, reg_covar=0.0)
        assert elbo(X, Q, *new) >= elbo(X, Q, *theta) - 1e-12  # M-step raises the bound
        assert e_step(X, *new)[1] >= elbo(X, Q, *new) - 1e-12  # l >= ELBO (Jensen)
        theta = new


def test_elbo_below_likelihood_for_any_Q(gmm3, rng):
    X, _, truth = gmm3
    ll = e_step(X, *truth)[1]
    for _ in range(10):
        Q = rng.dirichlet(np.ones(3), size=len(X))
        assert elbo(X, Q, *truth) <= ll


# ------------------------------------------------- the M-step is the maximiser


def test_m_step_with_known_z_is_gda(gmm3):
    X, z, _ = gmm3
    w, m, c = m_step(X, np.eye(3)[z], reg_covar=0.0)
    for j in range(3):
        Xj = X[z == j]
        assert w[j] == pytest.approx(len(Xj) / len(X), abs=1e-12)
        np.testing.assert_allclose(m[j], Xj.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(c[j], np.cov(Xj.T, bias=True), atol=1e-12)


def test_m_step_beats_perturbations(gmm3, rng):
    X = gmm3[0]
    Q = np.exp(e_step(X, *init_params(X, 3, "random", rng=1))[0])
    w, m, c = m_step(X, Q, reg_covar=0.0)
    best = elbo(X, Q, w, m, c)
    for _ in range(20):
        dw = np.abs(w + 0.01 * rng.normal(size=3))
        A = 0.05 * rng.normal(size=(3, 2, 2))
        c2 = c + np.einsum("kij,klj->kil", A, A)
        assert elbo(X, Q, dw / dw.sum(), m, c) <= best
        assert elbo(X, Q, w, m + 0.05 * rng.normal(size=m.shape), c) <= best
        assert elbo(X, Q, w, m, c2) <= best


# --------------------------------------------------------------- numerics


def test_far_points_have_finite_responsibilities(gmm3):
    X, _, truth = gmm3
    far = np.array([[1e4, -1e4], [3e3, 3e3]])
    log_resp, _ = e_step(far, *truth)
    R = np.exp(log_resp)
    assert np.all(np.isfinite(R))
    np.testing.assert_allclose(R.sum(axis=1), 1.0)
    m = GaussianMixture(3, init=truth, max_iter=1).fit(X)
    assert np.all(np.isfinite(m.predict_proba(far)))


def test_floor_keeps_single_point_component_definite():
    X = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 0.5], [10.0, 10.0]])
    resp = np.zeros((4, 2))
    resp[:3, 0] = 1.0
    resp[3, 1] = 1.0  # component 1 has one point: zero scatter
    _, _, c = m_step(X, resp, reg_covar=1e-6)
    np.testing.assert_allclose(c[1], 1e-6 * np.eye(2), atol=1e-15)
    np.linalg.cholesky(c[1])
    _, _, c0 = m_step(X, resp, reg_covar=0.0)
    with pytest.raises(ValueError, match="reg_covar"):
        log_gaussian(X, np.zeros((2, 2)), c0)


# --------------------------------------------------------------- behaviour


def test_recovers_true_parameters(gmm3):
    X, z, (_, m, c) = gmm3
    w = np.bincount(z) / len(z)  # the sample's own proportions
    g = GaussianMixture(3, n_init=3, seed=0).fit(X)
    perm = min(itertools.permutations(range(3)),
               key=lambda q: np.abs(g.means_[list(q)] - m).sum())
    perm = list(perm)
    np.testing.assert_allclose(g.means_[perm], m, atol=0.25)
    np.testing.assert_allclose(g.weights_[perm], w, atol=0.03)
    np.testing.assert_allclose(g.covariances_[perm], c, atol=0.5)


def test_restarts_keep_the_best(overlap4):
    g = GaussianMixture(4, init="random", n_init=6, seed=0).fit(overlap4)
    assert g.run_log_likelihoods_.shape == (6,)
    assert g.lower_bound_ == g.run_log_likelihoods_.max()
    one = GaussianMixture(4, init="random", n_init=1, seed=0).fit(overlap4)
    assert one.lower_bound_ == g.run_log_likelihoods_[0]


def test_predict_score_consistent(gmm3):
    X = gmm3[0]
    g = GaussianMixture(3, seed=0).fit(X)
    P = g.predict_proba(X)
    np.testing.assert_allclose(P.sum(axis=1), 1.0)
    np.testing.assert_array_equal(g.predict(X), P.argmax(axis=1))
    np.testing.assert_array_equal(g.fit_predict(X), g.predict(X))
    assert g.score(X) == pytest.approx(g.score_samples(X).mean())
    assert g.score_samples(X[:5]).shape == (5,)


def test_seed_reproducible_and_inputs_untouched(gmm3):
    X0, _, truth = gmm3
    X = X0.copy()
    a = GaussianMixture(3, seed=2).fit(X)
    b = GaussianMixture(3, seed=2).fit(X)
    np.testing.assert_array_equal(a.means_, b.means_)
    np.testing.assert_array_equal(X, X0)
    start = tuple(np.copy(t) for t in truth)
    GaussianMixture(3, init=start).fit(X)
    for s, t in zip(start, truth):
        np.testing.assert_array_equal(s, t)


@pytest.mark.parametrize("kwargs", [
    dict(n_components=0), dict(n_init=0), dict(max_iter=0), dict(tol=-1.0),
    dict(reg_covar=-1.0), dict(init="kmeans"),
])
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        GaussianMixture(**kwargs)


def test_bad_init_tuple_and_fit_errors(gmm3):
    X, _, (w, m, c) = gmm3
    bad = [
        (w[:2], m, c), (w, m[:, :1], c), (w, m, c[:, :1]),
        (np.array([0.5, 0.5, 0.5]), m, c), (np.array([1.2, -0.1, -0.1]), m, c),
        (w, m, np.array([c[0], c[1], np.zeros((2, 2))])),
        (w, m, np.array([c[0], c[1], [[1.0, 0.5], [0.0, 1.0]]])),
        (w, np.full((3, 2), np.nan), c), "not-a-start",
    ]
    for init in bad[:-1]:
        with pytest.raises(ValueError):
            GaussianMixture(3, init=init).fit(X)
    with pytest.raises(ValueError):
        init_params(X, 3, ("a", "b"))
    with pytest.raises(ValueError):
        GaussianMixture(5).fit(X[:4])
    with pytest.raises(RuntimeError):
        GaussianMixture(2).predict(X)
    g = GaussianMixture(2, seed=0).fit(X)
    with pytest.raises(ValueError):
        g.score(np.zeros((2, 3)))


def test_em_converged_flag(gmm3):
    X = gmm3[0]
    start = init_params(X, 3, rng=0)
    r = em(X, *start, max_iter=500, tol=1e-6)
    assert r.converged and r.n_iter < 500
    assert abs(r.history[-1] - r.history[-2]) < 1e-6
    assert r.means_path.shape == (r.n_iter + 1, 3, 2)
    assert r.covariances_path.shape == (r.n_iter + 1, 3, 2, 2)
    np.testing.assert_allclose(r.resp, np.exp(e_step(X, r.weights, r.means, r.covariances)[0]))
    r1 = em(X, *start, max_iter=2, tol=0)
    assert not r1.converged and r1.n_iter == 2
