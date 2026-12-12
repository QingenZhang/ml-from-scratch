import numpy as np
import pytest

SEED = 0


@pytest.fixture
def rng():
    """A fresh generator with a fixed seed, so every test is reproducible."""
    return np.random.default_rng(SEED)


# ------------------------------------------------ regression data (module 1)


@pytest.fixture
def reg_data(rng):
    """Well-conditioned regression: n=200, p=5, unit-scale X, noise 0.1, intercept 1.5."""
    n, p = 200, 5
    X = rng.normal(size=(n, p))
    coef = rng.normal(size=p)
    y = X @ coef + 1.5 + 0.1 * rng.normal(size=n)
    return X, y, coef


@pytest.fixture
def ill_data(rng):
    """Nearly collinear X = U diag(s) V^T with s from 1 to 1e-6, and a noiseless y = X b."""
    n, p = 200, 5
    U, _ = np.linalg.qr(rng.normal(size=(n, p)))
    V, _ = np.linalg.qr(rng.normal(size=(p, p)))
    X = U @ np.diag(np.logspace(0, -6, p)) @ V.T
    coef = rng.normal(size=p)
    return X, X @ coef, coef


@pytest.fixture
def wide_data(rng):
    """More features than samples: n=20, p=50."""
    X = rng.normal(size=(20, 50))
    y = rng.normal(size=20)
    return X, y
