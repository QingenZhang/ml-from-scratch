import warnings

import numpy as np
import pytest
from sklearn.decomposition import FastICA

from mlfs.core.gradcheck import check_grad
from mlfs.core.numerics import sigmoid
from mlfs.decomp.base import covariance, whitening_matrix
from mlfs.decomp.ica import (ICA, _random_orthogonal, amari_distance, log_density,
                             log_likelihood, log_likelihood_grad, sga)


_trapezoid = getattr(np, "trapezoid", None) or np.trapz  # NumPy < 2 has only trapz


def _mixing(rng, d=3, cond_max=5.0):
    while True:
        A = rng.normal(size=(d, d))
        if np.linalg.cond(A) < cond_max:
            return A


def _sources(kind, rng, n=2000, d=3):
    if kind == "laplace":
        return rng.laplace(scale=1 / np.sqrt(2), size=(n, d))
    if kind == "uniform":
        return rng.uniform(-np.sqrt(3), np.sqrt(3), size=(n, d))
    return rng.normal(size=(n, d))


@pytest.fixture
def mixed(rng):
    """n = 2000 samples of 3 independent Laplace sources, mixed by a well-conditioned A."""
    S = _sources("laplace", rng)
    A = _mixing(rng)
    return S @ A.T + np.array([1.0, -2.0, 0.5]), S, A


def _abs_corr(S, S_hat):
    d = S.shape[1]
    return np.abs(np.corrcoef(S.T, S_hat.T)[:d, d:])


def _one_to_one(C, thresh):
    """Each row and each column has exactly one entry above ``thresh``."""
    big = C > thresh
    return np.all(big.sum(axis=0) == 1) and np.all(big.sum(axis=1) == 1)


# ------------------------------------------------------------ gradient check


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_gradient_check(mixed, seed):
    X = mixed[0][:200] - mixed[0][:200].mean(axis=0)
    W = np.random.default_rng(seed).normal(size=(3, 3))
    res = check_grad(lambda w: log_likelihood(w, X), lambda w: log_likelihood_grad(w, X), W)
    assert res, res


def test_log_density():
    s = np.linspace(-10, 10, 201)
    g = sigmoid(s)
    np.testing.assert_allclose(log_density(s), np.log(g * (1 - g)), rtol=1e-8)
    big = np.array([-500.0, -40.0, 40.0, 500.0])  # g(1 - g) underflows or cancels here
    np.testing.assert_allclose(log_density(big), -np.abs(big) - 2 * np.log1p(np.exp(-np.abs(big))),
                               rtol=1e-12)
    assert np.isfinite(log_density(np.array([-1e4, 1e4]))).all()
    t = np.linspace(-60, 60, 200001)
    np.testing.assert_allclose(_trapezoid(np.exp(log_density(t)), t), 1.0, rtol=1e-8)


def test_log_likelihood_singular_is_minus_inf(mixed):
    assert log_likelihood(np.zeros((3, 3)), mixed[0]) == -np.inf


# ---------------------------------------------------- separation (the notes)


@pytest.mark.parametrize("kw", [{}, {"batch_size": 10}, {"whiten": False},
                                {"whiten": False, "batch_size": 10}])
def test_separates_laplace_sources(mixed, kw):
    X, S, A = mixed
    m = ICA(seed=0, **kw).fit(X)
    assert amari_distance(m.components_ @ A) < 0.05
    assert _one_to_one(_abs_corr(S, m.transform(X)), 0.99)


def test_agrees_with_fastica(mixed):
    X = mixed[0]
    ours = ICA(seed=0, batch_size=10).fit_transform(X)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk = FastICA(3, whiten="unit-variance", random_state=0).fit_transform(X)
    assert _one_to_one(_abs_corr(ours, sk), 0.99)


# ------------------------------------------------------- maximum likelihood


def test_full_batch_ascent_is_monotone(mixed, rng):
    X = mixed[0] - mixed[0].mean(axis=0)
    Z = X @ whitening_matrix(X).T
    run = sga(Z, _random_orthogonal(3, rng), lr=0.5, max_iter=1000, batch_size=len(Z), tol=0,
              rng=0)
    assert np.all(np.diff(run.history) >= -1e-12)
    assert np.linalg.norm(log_likelihood_grad(run.W, Z)) < 1e-3
    assert run.W_path.shape == (run.n_iter + 1, 3, 3) and run.history.shape == (run.n_iter + 1,)
    np.testing.assert_array_equal(run.W_path[-1], run.W)


def test_fitted_w_beats_other_starts(mixed, rng):
    X = mixed[0]
    m = ICA(seed=0, batch_size=10).fit(X)
    Z = (X - m.mean_) @ m.whitening_.T
    best = log_likelihood(m.unmixing_, Z)
    assert best > log_likelihood(np.eye(3), Z)
    for _ in range(20):
        assert best > log_likelihood(_random_orthogonal(3, rng), Z)


def test_history_is_score_of_training_data(mixed):
    X = mixed[0]
    for whiten in (True, False):
        m = ICA(seed=0, batch_size=10, whiten=whiten).fit(X)
        np.testing.assert_allclose(m.log_likelihood_history_[-1], m.score(X), rtol=1e-10)
        assert m.log_likelihood_history_.shape == (m.n_iter_ + 1,)


# -------------------------------------------------------------- ambiguities


def test_likelihood_invariant_to_permutation_and_sign(mixed, rng):
    X = mixed[0] - mixed[0].mean(axis=0)
    W = rng.normal(size=(3, 3))
    P = np.eye(3)[[2, 0, 1]] * np.array([1, -1, -1])[:, None]
    np.testing.assert_allclose(log_likelihood(P @ W, X), log_likelihood(W, X), rtol=1e-12)


@pytest.mark.parametrize("kind", ["gaussian", "uniform"])
def test_fails_on_gaussian_and_uniform(rng, kind):
    S = _sources(kind, rng)
    A = _mixing(rng)
    dists = [amari_distance(ICA(seed=s, batch_size=10).fit(S @ A.T).components_ @ A)
             for s in range(3)]
    assert min(dists) > 0.15


def test_amari_distance(rng):
    P = np.eye(4)[[3, 1, 0, 2]] * np.array([2.0, -0.5, 3.0, 1.0])
    assert amari_distance(P) == 0.0
    M = rng.normal(size=(4, 4))
    assert 0 < amari_distance(M) <= 1
    assert amari_distance(np.ones((3, 3))) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        amari_distance(np.ones((1, 1)))
    with pytest.raises(ValueError):
        amari_distance(np.ones((2, 3)))


# --------------------------------------------------------------- behaviour


def test_round_trip_and_shapes(mixed):
    X = mixed[0]
    m = ICA(seed=0, batch_size=10).fit(X)
    S_hat = m.transform(X)
    assert S_hat.shape == X.shape
    np.testing.assert_allclose(m.inverse_transform(S_hat), X, atol=1e-10)
    np.testing.assert_allclose(m.components_, m.unmixing_ @ m.whitening_)
    np.testing.assert_allclose(m.mixing_ @ m.components_, np.eye(3), atol=1e-10)
    assert m.n_features_in_ == 3


def test_whitened_sources_nearly_uncorrelated(mixed):
    X = mixed[0]
    S_hat = ICA(seed=0, batch_size=10).fit_transform(X)
    C = covariance(S_hat - S_hat.mean(axis=0))
    D = np.sqrt(np.diag(C))
    assert np.abs(C / np.outer(D, D) - np.eye(3)).max() < 0.05


def test_same_seed_same_result(mixed):
    X = mixed[0]
    a = ICA(seed=3, batch_size=10, max_iter=5).fit(X)
    b = ICA(seed=3, batch_size=10, max_iter=5).fit(X)
    np.testing.assert_array_equal(a.components_, b.components_)


def test_w_init(mixed):
    X = mixed[0]
    m = ICA(w_init=np.eye(3), max_iter=1, batch_size=10, seed=0).fit(X)
    assert m.n_iter_ == 1
    with pytest.raises(ValueError):
        ICA(w_init=np.eye(2)).fit(X)


@pytest.mark.parametrize("kw", [{"lr": 0}, {"max_iter": 0}, {"batch_size": 0}, {"tol": -1}])
def test_invalid_arguments_raise(kw):
    with pytest.raises(ValueError):
        ICA(**kw)


def test_errors(mixed, rng):
    X = mixed[0]
    with pytest.raises(RuntimeError):
        ICA().transform(X)
    with pytest.raises(ValueError):
        ICA(batch_size=5000).fit(X)
    with pytest.raises(ValueError):
        ICA().fit(np.column_stack([X, X[:, 0]]))  # dependent columns cannot be whitened
    m = ICA(seed=0, batch_size=10, max_iter=2).fit(X)
    with pytest.raises(ValueError):
        m.transform(X[:, :2])


def test_inputs_not_modified(mixed):
    X = mixed[0]
    X0, W0 = X.copy(), np.eye(3)
    ICA(w_init=W0, seed=0, batch_size=10, max_iter=3).fit(X)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(W0, np.eye(3))
