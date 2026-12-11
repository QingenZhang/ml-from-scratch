import numpy as np
import pytest
from sklearn.metrics import pairwise as skp

from mlfs.core.kernels import (linear_kernel, make_kernel, polynomial_kernel,
                               rbf_kernel, squared_distances)


@pytest.fixture
def data(rng):
    return rng.normal(size=(30, 4)), rng.normal(size=(12, 4))


def test_squared_distances_match_brute_force(data):
    X, Y = data
    brute = np.array([[np.sum((x - y) ** 2) for y in Y] for x in X])
    np.testing.assert_allclose(squared_distances(X, Y), brute, rtol=1e-10, atol=1e-12)


def test_squared_distances_self_is_exact():
    X = 1e4 + np.random.default_rng(0).normal(size=(20, 3))  # large offset: round-off
    D = squared_distances(X)
    assert np.all(D >= 0)
    assert np.all(np.diag(D) == 0)
    np.testing.assert_array_equal(D, D.T)


@pytest.mark.parametrize("with_Y", [False, True])
def test_linear_matches_sklearn(data, with_Y):
    X, Y = data
    Y = Y if with_Y else None
    np.testing.assert_allclose(linear_kernel(X, Y), skp.linear_kernel(X, Y), atol=1e-10)


@pytest.mark.parametrize("params", [{}, {"degree": 2, "gamma": 0.3, "coef0": 0.0},
                                    {"degree": 4, "coef0": 2.0}])
@pytest.mark.parametrize("with_Y", [False, True])
def test_polynomial_matches_sklearn(data, params, with_Y):
    X, Y = data
    Y = Y if with_Y else None
    np.testing.assert_allclose(polynomial_kernel(X, Y, **params),
                               skp.polynomial_kernel(X, Y, **params), rtol=1e-10)


@pytest.mark.parametrize("gamma", [None, 0.05, 2.0])
@pytest.mark.parametrize("with_Y", [False, True])
def test_rbf_matches_sklearn(data, gamma, with_Y):
    X, Y = data
    Y = Y if with_Y else None
    np.testing.assert_allclose(rbf_kernel(X, Y, gamma=gamma),
                               skp.rbf_kernel(X, Y, gamma=gamma), rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("kernel", [linear_kernel, polynomial_kernel, rbf_kernel])
def test_gram_matrices_are_symmetric_psd(data, kernel):
    X, _ = data
    K = kernel(X)
    np.testing.assert_allclose(K, K.T, rtol=1e-14)
    eig = np.linalg.eigvalsh(K)
    assert eig.min() >= -1e-10 * eig.max()


def test_rbf_diagonal_is_exactly_one(data):
    X, _ = data
    assert np.all(np.diag(rbf_kernel(X, gamma=3.0)) == 1.0)


def test_make_kernel_matches_direct_calls(data):
    X, Y = data
    np.testing.assert_array_equal(make_kernel("rbf", gamma=0.5)(X, Y),
                                  rbf_kernel(X, Y, gamma=0.5))
    np.testing.assert_array_equal(make_kernel("poly", degree=2)(X),
                                  polynomial_kernel(X, degree=2))
    np.testing.assert_array_equal(make_kernel("linear")(X), linear_kernel(X))
    assert make_kernel("rbf", gamma=0.5).params == {"gamma": 0.5}


def test_make_kernel_accepts_a_callable(data):
    X, _ = data
    def laplacian(X, Y=None, gamma=1.0):
        Y = X if Y is None else Y
        return np.exp(-gamma * np.abs(X[:, None, :] - Y[None, :, :]).sum(-1))
    k = make_kernel(laplacian, gamma=0.2)
    np.testing.assert_allclose(k(X), skp.laplacian_kernel(X, gamma=0.2), rtol=1e-12)


def test_bad_inputs_raise(data):
    X, Y = data
    with pytest.raises(ValueError):
        rbf_kernel(X[:, :3], Y)
    with pytest.raises(ValueError):
        linear_kernel(X[0])
    with pytest.raises(ValueError):
        rbf_kernel(X, gamma=-1.0)
    with pytest.raises(ValueError):
        polynomial_kernel(X, degree=1.5)
    with pytest.raises(ValueError):
        make_kernel("sigmoid")
    with pytest.raises(TypeError):
        make_kernel("rbf", degree=2)(X)
