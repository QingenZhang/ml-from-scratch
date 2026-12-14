import numpy as np
import pytest

from mlfs.decomp.base import covariance, flip_signs, standardize, top_eigh, whitening_matrix


@pytest.fixture
def corr_data(rng):
    L = rng.normal(size=(5, 5))
    return rng.normal(size=(300, 5)) @ L.T + rng.normal(size=5)


def test_standardize(corr_data):
    X = corr_data
    X0 = X.copy()
    mean, std = standardize(X, scale=True)
    np.testing.assert_allclose(mean, X.mean(axis=0))
    np.testing.assert_allclose(std, X.std(axis=0))  # divided by n
    np.testing.assert_array_equal(standardize(X)[1], np.ones(5))
    np.testing.assert_array_equal(X, X0)


def test_standardize_constant_feature(corr_data):
    X = corr_data.copy()
    X[:, 2] = 3.0
    _, std = standardize(X, scale=True)
    assert std[2] == 1.0


def test_covariance(corr_data):
    Xc = corr_data - corr_data.mean(axis=0)
    S = covariance(Xc)
    np.testing.assert_allclose(S, np.cov(Xc, rowvar=False, bias=True), rtol=1e-12)
    np.testing.assert_array_equal(S, S.T)


def test_top_eigh(corr_data):
    S = covariance(corr_data - corr_data.mean(axis=0))
    values, vectors = top_eigh(S)
    assert np.all(np.diff(values) <= 0)
    np.testing.assert_allclose(vectors @ vectors.T, np.eye(5), atol=1e-12)
    np.testing.assert_allclose(S @ vectors.T, vectors.T * values, atol=1e-10)
    v2, u2 = top_eigh(S, 2)
    np.testing.assert_allclose(v2, values[:2])
    np.testing.assert_allclose(u2, vectors[:2])
    for bad in (0, 6):
        with pytest.raises(ValueError):
            top_eigh(S, bad)
    with pytest.raises(ValueError):
        top_eigh(np.ones((2, 3)))


def test_flip_signs(rng):
    V = rng.normal(size=(4, 6))
    F = flip_signs(V)
    big = np.argmax(np.abs(F), axis=1)
    assert np.all(F[np.arange(4), big] > 0)
    np.testing.assert_array_equal(flip_signs(F), F)
    np.testing.assert_array_equal(flip_signs(-V), F)
    np.testing.assert_allclose(np.abs(F), np.abs(V))


def test_whitening_matrix(corr_data):
    Xc = corr_data - corr_data.mean(axis=0)
    K = whitening_matrix(Xc)
    np.testing.assert_allclose(covariance(Xc @ K.T), np.eye(5), atol=1e-10)


def test_whitening_rank_deficient_raises(rng):
    with pytest.raises(ValueError):
        whitening_matrix(rng.normal(size=(3, 5)))  # n < p
    X = rng.normal(size=(50, 3))
    X = np.column_stack([X, X[:, 0]])
    with pytest.raises(ValueError):
        whitening_matrix(X - X.mean(axis=0))
