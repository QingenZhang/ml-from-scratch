import inspect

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


# ------------------------------------------- scikit-learn version compatibility


@pytest.fixture
def sk_logistic():
    """Factory for scikit-learn's LogisticRegression that works across versions.

    ``sk_logistic(C=np.inf, **kwargs)``: ``C`` is the inverse penalty strength
    (``np.inf`` means unpenalised). scikit-learn 1.10 deprecated ``C`` in favour
    of ``alpha = 1 / C`` and removes ``C`` in 1.14; this passes whichever the
    installed version takes. Other keyword arguments go straight through.
    """
    from sklearn.linear_model import LogisticRegression

    takes_alpha = "alpha" in inspect.signature(LogisticRegression).parameters

    def make(C=np.inf, **kwargs):
        if takes_alpha:
            return LogisticRegression(alpha=0.0 if np.isinf(C) else 1.0 / C, **kwargs)
        if np.isinf(C):
            return LogisticRegression(penalty=None, **kwargs)
        return LogisticRegression(C=C, **kwargs)

    return make


# -------------------------------------------- classification data (module 2)


def _sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


@pytest.fixture
def binary_data(rng):
    """n=500, p=5, standard normal X, y ~ Bernoulli(sigmoid(Xw + 0.5)): classes overlap."""
    n, p = 500, 5
    X = rng.normal(size=(n, p))
    w = rng.normal(size=p)
    y = (rng.random(n) < _sigmoid(X @ w + 0.5)).astype(int)
    return X, y


@pytest.fixture
def multi_data(rng):
    """n=500, p=5, K=4 classes drawn from softmax(XW)."""
    n, p, K = 500, 5, 4
    X = rng.normal(size=(n, p))
    W = rng.normal(size=(p, K))
    Z = X @ W
    P = np.exp(Z - Z.max(axis=1, keepdims=True))
    P /= P.sum(axis=1, keepdims=True)
    y = (rng.random(n)[:, None] > np.cumsum(P, axis=1)).sum(axis=1)
    return X, y


@pytest.fixture
def count_data(rng):
    """n=500, p=5, X scaled by 0.3, y ~ Poisson(exp(Xw + 1))."""
    n, p = 500, 5
    X = 0.3 * rng.normal(size=(n, p))
    w = rng.normal(size=p)
    y = rng.poisson(np.exp(X @ w + 1.0)).astype(float)
    return X, y


def numerical_jacobian(f, x, eps=1e-6):
    """Central-difference Jacobian of a vector function; column j is df/dx_j."""
    x = np.asarray(x, dtype=float)
    cols = []
    for j in range(x.size):
        e = np.zeros_like(x)
        e[j] = eps
        cols.append((np.asarray(f(x + e)) - np.asarray(f(x - e))) / (2 * eps))
    return np.stack(cols, axis=-1)


@pytest.fixture
def jacobian():
    """The ``numerical_jacobian`` helper, as a fixture so test files need no import."""
    return numerical_jacobian
