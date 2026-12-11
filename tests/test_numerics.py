import warnings

import numpy as np
import pytest
from scipy.special import logsumexp as scipy_logsumexp

from mlfs.core.gradcheck import check_grad
from mlfs.core.numerics import (cho_solve, cholesky, cholesky_solve, log_sigmoid,
                                log_softmax, logsumexp, sigmoid, softmax,
                                solve_triangular)


def spd(rng, n=6):
    M = rng.normal(size=(n, n))
    return M @ M.T + n * np.eye(n)


# ---------------------------------------------------------------- logsumexp

def test_logsumexp_matches_naive_on_moderate_inputs(rng):
    a = rng.normal(size=10)
    assert np.isclose(logsumexp(a), np.log(np.sum(np.exp(a))), rtol=1e-14)


def test_logsumexp_does_not_overflow():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isclose(logsumexp([1000.0, 1000.0]), 1000.0 + np.log(2.0))
        assert np.isclose(logsumexp([-1000.0, -1000.0]), -1000.0 + np.log(2.0))


def test_logsumexp_axis_and_keepdims_match_scipy(rng):
    a = 50 * rng.normal(size=(4, 5, 3))
    for axis in (None, 0, 1, -1, (0, 2)):
        for keepdims in (False, True):
            ours = logsumexp(a, axis=axis, keepdims=keepdims)
            ref = scipy_logsumexp(a, axis=axis, keepdims=keepdims)
            assert np.shape(ours) == np.shape(ref)
            np.testing.assert_allclose(ours, ref, rtol=1e-13)


def test_logsumexp_of_all_minus_inf_is_minus_inf():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert logsumexp([-np.inf, -np.inf]) == -np.inf
        out = logsumexp(np.array([[-np.inf, -np.inf], [0.0, 0.0]]), axis=1)
    assert out[0] == -np.inf and np.isclose(out[1], np.log(2.0))


def test_logsumexp_returns_python_float_for_full_reduction(rng):
    assert isinstance(logsumexp(rng.normal(size=3)), float)


# ------------------------------------------------------------------ sigmoid

def test_sigmoid_matches_naive_on_moderate_inputs(rng):
    z = 5 * rng.normal(size=20)
    np.testing.assert_allclose(sigmoid(z), 1 / (1 + np.exp(-z)), rtol=1e-14)


def test_sigmoid_has_no_overflow_and_correct_limits():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        s = sigmoid(np.array([-1000.0, 0.0, 1000.0, -np.inf, np.inf]))
    np.testing.assert_array_equal(s, [0.0, 0.5, 1.0, 0.0, 1.0])


def test_sigmoid_symmetry(rng):
    z = 10 * rng.normal(size=20)
    np.testing.assert_allclose(sigmoid(-z), 1 - sigmoid(z), atol=1e-15)


def test_sigmoid_derivative_passes_gradcheck(rng):
    z = 3 * rng.normal(size=8)
    assert check_grad(lambda z: np.sum(sigmoid(z)),
                      lambda z: sigmoid(z) * (1 - sigmoid(z)), z)


def test_log_sigmoid_is_accurate_in_the_tails():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert log_sigmoid(-1000.0) == -1000.0
        assert log_sigmoid(1000.0) == 0.0
        # log(sigmoid(40)) = -log(1 + e^-40) ~ -e^-40, lost by log(sigmoid(.))
        assert np.isclose(log_sigmoid(40.0), -np.exp(-40.0), rtol=1e-12)


def test_log_sigmoid_matches_log_of_sigmoid(rng):
    z = 5 * rng.normal(size=20)
    np.testing.assert_allclose(log_sigmoid(z), np.log(sigmoid(z)), rtol=1e-12)


# ------------------------------------------------------------------ softmax

def test_softmax_rows_sum_to_one_and_are_shift_invariant(rng):
    Z = 3 * rng.normal(size=(5, 4))
    P = softmax(Z)
    np.testing.assert_allclose(P.sum(axis=1), 1.0, rtol=1e-14)
    np.testing.assert_allclose(softmax(Z + rng.normal(size=(5, 1)) * 100), P,
                               rtol=1e-12)


def test_softmax_is_finite_for_huge_logits():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = softmax(np.array([[1000.0, 1000.0, 0.0]]))
    np.testing.assert_allclose(P, [[0.5, 0.5, 0.0]], atol=1e-300)


def test_log_softmax_is_log_of_softmax(rng):
    Z = 3 * rng.normal(size=(5, 4))
    for axis in (0, 1):
        np.testing.assert_allclose(np.exp(log_softmax(Z, axis=axis)),
                                   softmax(Z, axis=axis), rtol=1e-13)


def test_log_softmax_keeps_digits_for_tiny_probabilities():
    out = log_softmax(np.array([0.0, -800.0]))
    assert np.isclose(out[1], -800.0)  # log(softmax) would give -inf


# --------------------------------------------------------- Cholesky solves

def test_cholesky_factor_reconstructs_A(rng):
    A = spd(rng)
    L = cholesky(A)
    np.testing.assert_allclose(L @ L.T, A, rtol=1e-12)
    assert np.allclose(L, np.tril(L))


@pytest.mark.parametrize("lower", [True, False])
@pytest.mark.parametrize("k", [None, 3])
def test_solve_triangular_matches_numpy(rng, lower, k):
    T = np.tril(rng.normal(size=(6, 6))) + 4 * np.eye(6)
    T = T if lower else T.T
    b = rng.normal(size=6 if k is None else (6, k))
    np.testing.assert_allclose(solve_triangular(T, b, lower=lower),
                               np.linalg.solve(T, b), rtol=1e-11)


@pytest.mark.parametrize("k", [None, 4])
def test_cholesky_solve_matches_numpy(rng, k):
    A = spd(rng, 8)
    b = rng.normal(size=8 if k is None else (8, k))
    x = cholesky_solve(A, b)
    assert x.shape == b.shape
    np.testing.assert_allclose(x, np.linalg.solve(A, b), rtol=1e-11)


def test_cho_solve_reuses_one_factor(rng):
    A = spd(rng)
    L = cholesky(A)
    for _ in range(3):
        b = rng.normal(size=6)
        np.testing.assert_allclose(A @ cho_solve(L, b), b, atol=1e-12)


def test_inputs_are_not_modified(rng):
    A, b = spd(rng), rng.normal(size=6)
    A0, b0 = A.copy(), b.copy()
    cholesky_solve(A, b, jitter=1e-3)
    np.testing.assert_array_equal(A, A0)
    np.testing.assert_array_equal(b, b0)


def test_cholesky_rejects_indefinite_until_jitter_fixes_it():
    A = np.diag([1.0, -0.5, 2.0])
    with pytest.raises(np.linalg.LinAlgError):
        cholesky(A)
    L = cholesky(A, jitter=1.0)
    np.testing.assert_allclose(L @ L.T, A + np.eye(3))


def test_cholesky_rejects_non_square():
    with pytest.raises(ValueError):
        cholesky(np.ones((2, 3)))
