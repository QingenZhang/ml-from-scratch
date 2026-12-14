import numpy as np
import pytest

from mlfs.mixture.base import init_centroids, kmeans_plusplus, random_centroids


def _row_indices(X, C):
    """Index of the row of X equal to each row of C (asserting there is one)."""
    eq = np.all(X[None, :, :] == C[:, None, :], axis=2)
    assert eq.any(axis=1).all()
    return eq.argmax(axis=1)


# ------------------------------------------------------------- random init


def test_random_centroids_are_distinct_rows(rng):
    X = rng.normal(size=(30, 3))
    C = random_centroids(X, 7, rng)
    assert C.shape == (7, 3)
    assert len(set(_row_indices(X, C))) == 7
    C[0] = 99.0
    assert not np.any(X == 99.0)  # a copy


def test_random_centroids_uniform(rng):
    X = np.arange(5.0)[:, None]
    counts = np.zeros(5)
    for _ in range(4000):
        counts[random_centroids(X, 2, rng)[:, 0].astype(int)] += 1
    np.testing.assert_allclose(counts / counts.sum(), 0.2, atol=0.02)


# --------------------------------------------------------------- k-means++


def test_kmeanspp_rows_distinct(rng):
    X = rng.normal(size=(50, 4))
    for _ in range(20):
        C = kmeans_plusplus(X, 10, rng)
        assert len(set(_row_indices(X, C))) == 10


def test_kmeanspp_never_repicks_a_duplicate(rng):
    X = np.array([[0.0, 0.0]] * 20 + [[1.0, 1.0]] * 20 + [[5.0, 0.0]])
    for _ in range(200):
        C = kmeans_plusplus(X, 3, rng)
        assert len({tuple(c) for c in C}) == 3


def test_kmeanspp_fewer_distinct_points_than_k(rng):
    X = np.array([[0.0], [0.0], [1.0]])
    C = kmeans_plusplus(X, 3, rng)
    assert C.shape == (3, 1) and set(C[:, 0]) == {0.0, 1.0}


def test_kmeanspp_second_centre_is_d2_sampled(rng):
    X = np.array([[0.0], [1.0], [3.0], [6.0]])
    hits = {i: np.zeros(4) for i in range(4)}
    for _ in range(20_000):
        C = kmeans_plusplus(X, 2, rng)
        first, second = _row_indices(X, C)
        hits[first][second] += 1
    for first, h in hits.items():
        d2 = (X[:, 0] - X[first, 0]) ** 2
        np.testing.assert_allclose(h / h.sum(), d2 / d2.sum(), atol=0.03)


def test_kmeanspp_one_per_blob(rng):
    k = 5
    centres = 20.0 * np.arange(k)[:, None] * np.array([[1.0, 0.0]])
    y = np.repeat(np.arange(k), 40)
    X = centres[y] + rng.normal(size=(200, 2))
    pp = rnd = 0
    for _ in range(200):
        pp += len(set(y[_row_indices(X, kmeans_plusplus(X, k, rng))])) == k
        rnd += len(set(y[_row_indices(X, random_centroids(X, k, rng))])) == k
    assert pp >= 170 and pp > rnd + 100  # random hits all five blobs ~4% of the time


# ---------------------------------------------------------- init_centroids


def test_init_array_is_copied():
    X = np.arange(12.0).reshape(6, 2)
    start = np.array([[0.0, 0.0], [1.0, 1.0]])
    C = init_centroids(X, 2, start)
    np.testing.assert_array_equal(C, start)
    C[0, 0] = 7.0
    assert start[0, 0] == 0.0


@pytest.mark.parametrize("init", ["k-means++", "random"])
def test_init_int_seed_reproducible(init):
    X = np.random.default_rng(1).normal(size=(40, 2))
    np.testing.assert_array_equal(init_centroids(X, 4, init, rng=3), init_centroids(X, 4, init, rng=3))


@pytest.mark.parametrize("k, init", [
    (0, "random"), (7, "random"), (2, "kmeans"), (2, np.zeros((3, 2))),
    (2, np.zeros((2, 3))), (2, np.array([[0.0, np.nan], [1.0, 1.0]])),
])
def test_init_errors(k, init):
    X = np.arange(12.0).reshape(6, 2)
    with pytest.raises(ValueError):
        init_centroids(X, k, init, rng=0)
