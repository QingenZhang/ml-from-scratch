"""Every Gram matrix the SVM package builds is symmetric positive semi-definite (notes 5.4)."""

import numpy as np
import pytest

from mlfs.svm.base import kernel_function

KERNELS = [
    ("linear", {}),
    ("poly", {"degree": 2, "gamma": 0.5, "coef0": 1.0}),
    ("poly", {"degree": 5, "gamma": 0.2, "coef0": 0.0}),
    ("rbf", {"gamma": 0.1}),
    ("rbf", {"gamma": 10.0}),
]


@pytest.mark.parametrize("kernel,params", KERNELS)
def test_gram_is_symmetric_psd(rng, kernel, params):
    X = rng.normal(size=(60, 4))
    K = kernel_function(kernel, **params)(X)
    np.testing.assert_array_equal(K, K.T)
    eig = np.linalg.eigvalsh(K)
    assert eig[0] >= -1e-10 * np.abs(eig).max()


def test_a_non_kernel_fails_the_check(rng):
    """k(x, z) = -||x - z||^2 is symmetric but not PSD, so the check can fail."""
    X = rng.normal(size=(30, 3))
    K = -np.sum((X[:, None, :] - X[None, :, :]) ** 2, axis=2)
    assert np.linalg.eigvalsh(K)[0] < -1e-3 * np.abs(K).max()
