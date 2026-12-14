import numpy as np
import pytest
from sklearn.cluster import KMeans as SkKMeans

from mlfs.mixture.base import init_centroids
from mlfs.mixture.kmeans import KMeans, _update, assign, distortion, lloyd


def _sk(X, start, tol=0.0):
    return SkKMeans(len(start), init=start, n_init=1, tol=tol, algorithm="lloyd").fit(X)


def _non_increasing(h, rtol=1e-9):
    return np.all(np.diff(h) <= rtol * h[:-1])


# ------------------------------------------------- agreement with scikit-learn


@pytest.mark.parametrize("data, k", [("blobs4", 4), ("overlap5", 6), ("overlap5", 3)])
@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_sklearn_from_same_start(request, data, k, init, seed):
    X = request.getfixturevalue(data)
    X = X[0] if isinstance(X, tuple) else X
    start = init_centroids(X, k, init, rng=seed)
    ours = KMeans(k, init=start, tol=0).fit(X)
    ref = _sk(X, start)
    np.testing.assert_allclose(ours.cluster_centers_, ref.cluster_centers_, rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(ours.labels_, ref.labels_)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-8)
    assert ours.converged_


def test_matches_sklearn_default_tol(overlap5):
    start = init_centroids(overlap5, 6, "k-means++", rng=4)
    ours = KMeans(6, init=start).fit(overlap5)
    ref = _sk(overlap5, start, tol=1e-4)
    assert ours.inertia_ == pytest.approx(ref.inertia_, rel=1e-6)


# ------------------------------------------------ coordinate descent (ch. 10)


@pytest.mark.parametrize("init", ["k-means++", "random"])
@pytest.mark.parametrize("seed", range(5))
def test_history_never_increases(overlap5, init, seed):
    m = KMeans(6, init=init, n_init=1, tol=0, seed=seed).fit(overlap5)
    assert _non_increasing(m.inertia_history_)
    assert m.inertia_history_[-1] == pytest.approx(m.inertia_)
    assert len(m.inertia_history_) == m.n_iter_ + 1


def test_each_half_step_does_not_increase_J(overlap5):
    X, k = overlap5, 6
    mu = init_centroids(X, k, "random", rng=0)
    c, _ = assign(X, mu)
    for _ in range(30):
        J = distortion(X, mu, c)
        mu = _update(X, c, k)
        J_mu = distortion(X, mu, c)
        c, _ = assign(X, mu)
        J_c = distortion(X, mu, c)
        assert J_mu <= J * (1 + 1e-12) and J_c <= J_mu * (1 + 1e-12)


def test_fixed_point_at_convergence(overlap5):
    m = KMeans(6, n_init=1, tol=0, seed=0).fit(overlap5)
    for j in range(6):
        np.testing.assert_allclose(m.cluster_centers_[j], overlap5[m.labels_ == j].mean(axis=0),
                                   atol=1e-12)
    np.testing.assert_array_equal(assign(overlap5, m.cluster_centers_)[0], m.labels_)


def test_lloyd_records_path(blobs4):
    X, _ = blobs4
    start = init_centroids(X, 4, "random", rng=0)
    res = lloyd(X, start, tol=0)
    assert res.center_path.shape == (res.n_iter + 1, 4, 2)
    np.testing.assert_array_equal(res.center_path[0], start)
    np.testing.assert_array_equal(res.center_path[-1], res.centers)
    for t in range(res.n_iter + 1):
        labels, _ = assign(X, res.center_path[t])
        assert res.history[t] == pytest.approx(distortion(X, res.center_path[t], labels))


def test_lloyd_max_iter():
    X = np.random.default_rng(0).normal(size=(500, 2))
    res = lloyd(X, X[:8], max_iter=1, tol=0)
    assert res.n_iter == 1 and not res.converged and len(res.history) == 2


# --------------------------------------------------------------- restarts


def test_restarts_keep_the_best(overlap5):
    m = KMeans(6, init="random", n_init=10, seed=0).fit(overlap5)
    assert m.run_inertias_.shape == (10,)
    assert m.inertia_ == m.run_inertias_.min()
    single = KMeans(6, init="random", n_init=1, seed=0).fit(overlap5)
    assert single.inertia_ == m.run_inertias_[0]  # same rng stream: run 0 is the single run
    assert m.inertia_ <= single.inertia_


def test_array_init_ignores_n_init(blobs4):
    X, _ = blobs4
    m = KMeans(4, init=X[:4], n_init=10).fit(X)
    assert m.run_inertias_.shape == (1,)


# ---------------------------------------------------------- empty clusters


def test_empty_cluster_is_relocated(blobs4):
    X, _ = blobs4
    start = np.array([[0.0, 0.0], [8.0, 0.0], [4.0, 8.0], [1000.0, 1000.0]])
    res = lloyd(X, start, tol=0)
    assert np.bincount(res.labels, minlength=4).min() > 0
    assert _non_increasing(res.history)


def test_update_relocates_to_farthest_point():
    X = np.array([[0.0], [1.0], [2.0], [10.0]])
    centers = _update(X, np.array([0, 0, 0, 0]), 2)
    assert centers[0, 0] == pytest.approx(3.25)
    assert centers[1, 0] == 10.0


# ---------------------------------------------------------------- behaviour


def test_recovers_separated_blobs(blobs4):
    X, y = blobs4
    m = KMeans(4, seed=0).fit(X)
    # a bijection between found clusters and true blobs
    pairs = set(zip(m.labels_, y))
    assert len(pairs) == 4 and len({a for a, _ in pairs}) == 4


def test_predict_transform_score(overlap5):
    m = KMeans(6, seed=0).fit(overlap5)
    np.testing.assert_array_equal(m.predict(overlap5), m.labels_)
    np.testing.assert_array_equal(m.fit_predict(overlap5), m.labels_)
    T = m.transform(overlap5[:10])
    assert T.shape == (10, 6)
    np.testing.assert_allclose(np.argmin(T, axis=1), m.labels_[:10])
    assert m.score(overlap5) == pytest.approx(-m.inertia_)
    assert -m.score(overlap5) == pytest.approx(np.sum(m.transform(overlap5).min(axis=1) ** 2))
    assert distortion(overlap5, m.cluster_centers_, m.labels_) == pytest.approx(m.inertia_)


def test_seed_reproducible_and_inputs_untouched(overlap5):
    X = overlap5.copy()
    a = KMeans(6, seed=3).fit(X)
    b = KMeans(6, seed=3).fit(X)
    np.testing.assert_array_equal(a.cluster_centers_, b.cluster_centers_)
    np.testing.assert_array_equal(X, overlap5)
    start = X[:6].copy()
    KMeans(6, init=start).fit(X)
    np.testing.assert_array_equal(start, overlap5[:6])


@pytest.mark.parametrize("kwargs", [
    dict(n_clusters=0), dict(n_init=0), dict(max_iter=0), dict(tol=-1.0), dict(init="kmeans"),
])
def test_bad_arguments(kwargs):
    with pytest.raises(ValueError):
        KMeans(**kwargs)


def test_too_many_clusters_and_unfitted():
    X = np.zeros((3, 2))
    with pytest.raises(ValueError):
        KMeans(4).fit(X)
    with pytest.raises(RuntimeError):
        KMeans(2).predict(X)
    m = KMeans(2, seed=0).fit(np.arange(8.0).reshape(4, 2))
    with pytest.raises(ValueError):
        m.predict(np.zeros((2, 3)))
