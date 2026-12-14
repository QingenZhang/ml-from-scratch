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


# ------------------------------------- generative classifiers (module 3)


@pytest.fixture
def gauss2_data(rng):
    """K=2, p=4, n=400: x | y=k ~ N(mu_k, Sigma) with one shared Sigma (the notes' GDA)."""
    n, p = 400, 4
    A = rng.normal(size=(p, p))
    cov = A @ A.T / p + 0.5 * np.eye(p)
    means = rng.normal(size=(2, p))
    y = rng.integers(0, 2, n)
    X = means[y] + rng.multivariate_normal(np.zeros(p), cov, size=n)
    return X, y


@pytest.fixture
def gauss3_data(rng):
    """K=3, p=4, n=600: x | y=k ~ N(mu_k, Sigma_k), a different Sigma_k per class."""
    n, p, K = 600, 4, 3
    y = rng.integers(0, K, n)
    means = 2.0 * rng.normal(size=(K, p))
    X = np.empty((n, p))
    for k in range(K):
        A = rng.normal(size=(p, p))
        rows = y == k
        X[rows] = means[k] + rng.normal(size=(rows.sum(), p)) @ A.T
    return X, y


@pytest.fixture
def binary_counts(rng):
    """Bernoulli NB data: n=300, p=20 binary features, K=3, phi_{j|k} in [0.1, 0.9]."""
    n, p, K = 300, 20, 3
    phi = rng.uniform(0.1, 0.9, size=(K, p))
    y = rng.integers(0, K, n)
    X = (rng.random((n, p)) < phi[y]).astype(float)
    return X, y


@pytest.fixture
def word_counts(rng):
    """Multinomial NB data: n=300 documents of 5 to 40 words, vocabulary 30, K=3."""
    n, V, K = 300, 30, 3
    phi = rng.dirichlet(5.0 * np.ones(V), size=K)  # no word is rare enough to go unseen
    y = rng.integers(0, K, n)
    lengths = rng.integers(5, 41, n)
    X = np.stack([rng.multinomial(lengths[i], phi[y[i]]) for i in range(n)]).astype(float)
    return X, y


@pytest.fixture
def sk_qda_is_mle():
    """True if the installed scikit-learn's QDA divides Sigma_k by n_k (the MLE).

    Older versions divided by n_k - 1, so their QDA is a different estimator.
    Probed on a tiny data set rather than guessed from the version number.
    """
    from sklearn.discriminant_analysis import QuadraticDiscriminantAnalysis

    X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [5.0, 5.0], [6.0, 5.0], [5.0, 6.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    sk = QuadraticDiscriminantAnalysis(store_covariance=True).fit(X, y)
    return bool(np.allclose(sk.covariance_[0], np.cov(X[:3].T, bias=True)))


# --------------------------------------------------- kernels and SVM (module 4)


@pytest.fixture
def svm_linear_data(rng):
    """n=400, p=5 standardised features, labels {0, 1} from a noisy hyperplane (not separable)."""
    n, p = 400, 5
    X = rng.normal(size=(n, p))
    w = rng.normal(size=p)
    y = (X @ w + 0.5 + 0.7 * rng.normal(size=n) > 0).astype(int)
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    return X, y


@pytest.fixture
def svm_ring_data(rng):
    """n=200, p=2: a noisy disc (class 0) inside a noisy ring (class 1); no line separates them."""
    n = 200
    y = np.repeat([0, 1], n // 2)
    radius = np.where(y == 0, rng.uniform(0.0, 1.0, n), rng.uniform(1.3, 2.3, n))
    angle = rng.uniform(0.0, 2.0 * np.pi, n)
    X = np.column_stack([radius * np.cos(angle), radius * np.sin(angle)])
    X += 0.3 * rng.normal(size=X.shape)
    return X, y


# ------------------------------------------------ clustering and EM (module 8)


@pytest.fixture
def blobs4(rng):
    """Four well-separated 2-d Gaussian blobs, 100 points each, sd 1, centres 8 apart."""
    centres = np.array([[0.0, 0.0], [8.0, 0.0], [0.0, 8.0], [8.0, 8.0]])
    y = np.repeat(np.arange(4), 100)
    return centres[y] + rng.normal(size=(400, 2)), y


@pytest.fixture
def overlap5(rng):
    """Overlapping clusters in 5-d: 300 points around 6 random centres, sd 1.5."""
    centres = 3.0 * rng.normal(size=(6, 5))
    y = rng.integers(0, 6, 300)
    return centres[y] + 1.5 * rng.normal(size=(300, 5))


@pytest.fixture
def gmm3(rng):
    """600 points from a known 3-component 2-d mixture (two elongated, one round), with z."""
    weights = np.array([0.5, 0.3, 0.2])
    means = np.array([[0.0, 0.0], [6.0, 5.0], [-5.0, 5.0]])
    covs = np.array([[[4.0, 1.5], [1.5, 1.0]], [[0.5, 0.0], [0.0, 2.0]], [[1.0, 0.0], [0.0, 1.0]]])
    z = rng.choice(3, size=600, p=weights)
    X = means[z] + np.einsum("nij,nj->ni", np.linalg.cholesky(covs)[z], rng.normal(size=(600, 2)))
    return X, z, (weights, means, covs)
