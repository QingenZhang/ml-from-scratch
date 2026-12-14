import numpy as np
import pytest
from sklearn.svm import SVC as SkSVC

from mlfs.core.gradcheck import check_grad
from mlfs.core.kernels import rbf_kernel
from mlfs.svm.base import hinge_objective
from mlfs.svm.smo import SVC, _smo_max_violating, _up_low, dual_objective, take_step

TOL = 1e-8


def _pm(y):
    return np.where(np.asarray(y) == 1, 1.0, -1.0)


def _sk_alphas(sk, n):
    a = np.zeros(n)
    a[sk.support_] = np.abs(sk.dual_coef_[0])
    return a


# ------------------------------------------------------- gradient check


def test_dual_gradient_is_one_minus_y_times_u(rng, svm_ring_data):
    X, y = svm_ring_data
    y = _pm(y)
    K = rbf_kernel(X, gamma=0.5)
    a = rng.uniform(0, 1, size=len(y))
    grad = 1.0 - y * (K @ (a * y))  # what the code relies on: u = K (alpha * y)
    assert check_grad(lambda v: dual_objective(v, y, K), lambda v: grad, a, tol=1e-7)


def test_take_step_maximises_W_along_the_pair(rng, svm_ring_data):
    X, y = svm_ring_data
    y = _pm(y)
    K = rbf_kernel(X, gamma=0.5)
    C = 10.0
    # start near the optimum, so steps between free support vectors stay inside the box
    a = _smo_max_violating(K, y, C, 1e-8, 10_000)[0]
    free = np.flatnonzero((a > 0.05 * C) & (a < 0.95 * C))
    a[free] += 0.01 * C * rng.uniform(-1, 1, size=len(free))
    a[free[0]] -= a @ y * y[free[0]]  # restore sum a y = 0
    u = K @ (a * y)
    n_unclipped = 0
    for _ in range(20):
        i, j = rng.choice(free, size=2, replace=False)
        a0 = a.copy()
        d = np.zeros(len(y))
        d[j], d[i] = 1.0, -y[i] * y[j]  # direction along the line (6.22)
        slope0 = abs(d @ (1.0 - y * (K @ (a0 * y))))
        if not take_step(i, j, a, y, K, u, C):
            continue
        np.testing.assert_allclose(u, K @ (a * y), atol=1e-10)
        assert dual_objective(a, y, K) >= dual_objective(a0, y, K) - 1e-12
        if 0 < a[i] < C and 0 < a[j] < C:  # unclipped: the derivative along d vanishes
            h = 1e-6
            deriv = (dual_objective(a + h * d, y, K) - dual_objective(a - h * d, y, K)) / (2 * h)
            assert abs(deriv) <= 1e-7 * max(slope0, 1.0)
            n_unclipped += 1
    assert n_unclipped >= 15


# ---------------------------------------------------- scikit-learn


CASES = [
    ("ring", "rbf", {"gamma": 0.5}, 0.5),
    ("ring", "rbf", {"gamma": 0.5}, 10.0),
    ("ring", "poly", {"degree": 3, "gamma": 0.5, "coef0": 1.0}, 1.0),
    ("linear", "linear", {}, 0.25),
]


@pytest.fixture
def datasets(svm_ring_data, svm_linear_data):
    return {"ring": svm_ring_data, "linear": svm_linear_data}


@pytest.mark.parametrize("data,kernel,params,C", CASES)
def test_matches_sklearn(datasets, rng, data, kernel, params, C):
    X, y = datasets[data]
    ours = SVC(C=C, kernel=kernel, tol=TOL, **params).fit(X, y)
    sk = SkSVC(C=C, kernel=kernel, tol=TOL, **params).fit(X, y)
    assert ours.converged_
    np.testing.assert_array_equal(np.sort(ours.support_), np.sort(sk.support_))
    if kernel == "linear":  # alpha need not be unique; w and b are
        np.testing.assert_allclose(ours.coef_, sk.coef_[0], atol=1e-5)
    else:
        np.testing.assert_allclose(ours.alphas_, _sk_alphas(sk, len(y)), atol=1e-5)
    assert ours.intercept_ == pytest.approx(sk.intercept_[0], abs=1e-5)
    X_new = X[:50] + 0.1 * rng.normal(size=X[:50].shape)
    np.testing.assert_allclose(ours.decision_function(X_new), sk.decision_function(X_new),
                               atol=1e-5)
    np.testing.assert_array_equal(ours.predict(X_new), sk.predict(X_new))


# ------------------------------------------------------------ invariants


@pytest.mark.parametrize("C", [0.5, 10.0])
def test_kkt_conditions_hold(svm_ring_data, C):
    X, y = svm_ring_data
    tol = 1e-3
    m = SVC(C=C, gamma=0.5, tol=tol).fit(X, y)
    a, yf = m.alphas_, _pm(y) * m.decision_function(X)
    slack = 2 * tol
    assert np.all(yf[a == 0] >= 1 - slack)  # (6.16)
    assert np.all(yf[a == C] <= 1 + slack)  # (6.17)
    free = (a > 0) & (a < C)
    assert free.any()
    assert np.all(np.abs(yf[free] - 1) <= slack)  # (6.18)


def test_feasibility(svm_ring_data):
    X, y = svm_ring_data
    m = SVC(C=2.0, gamma=0.5, tol=1e-6).fit(X, y)
    assert np.all((m.alphas_ >= 0) & (m.alphas_ <= 2.0))
    assert abs(m.alphas_ @ _pm(y)) < 1e-10


def test_W_never_decreases(svm_ring_data):
    X, y = svm_ring_data
    y = _pm(y)
    K = rbf_kernel(X, gamma=0.5)
    C = 1.0
    a, u = np.zeros(len(y)), np.zeros(len(y))
    W = [0.0]
    idx = np.arange(len(y))
    for _ in range(300):  # the max-violating choices, step by step
        F = u - y
        up, low = _up_low(a, y, C)
        i, j = idx[up][np.argmin(F[up])], idx[low][np.argmax(F[low])]
        if F[j] - F[i] <= 2e-8:
            break
        take_step(i, j, a, y, K, u, C)
        W.append(dual_objective(a, y, K))
    assert np.all(np.diff(W) >= -1e-12)
    final = _smo_max_violating(K, y, C, 1e-8, 10_000)
    assert dual_objective(final[0], y, K) >= W[-1] - 1e-12


def test_strong_duality_for_the_linear_kernel(svm_linear_data):
    X, y = svm_linear_data
    C = 0.25
    m = SVC(C=C, kernel="linear", tol=TOL).fit(X, y)
    n = len(y)
    primal = n * C * hinge_objective(X, _pm(y), m.coef_, m.intercept_, 1.0 / (n * C))[0]
    assert primal == pytest.approx(m.dual_objective_, rel=1e-6)


def test_hard_margin_limit(rng):
    X = rng.normal(size=(60, 2))
    y = (X[:, 0] + 0.5 * X[:, 1] > 0).astype(int)
    keep = np.abs(X[:, 0] + 0.5 * X[:, 1]) > 0.3  # leave a gap: separable
    X, y = X[keep], y[keep]
    m = SVC(C=1e6, kernel="linear", tol=1e-10).fit(X, y)
    yf = _pm(y) * m.decision_function(X)
    assert np.all(yf >= 1 - 1e-6)
    s = X @ m.coef_
    b_613 = -(s[y == 0].max() + s[y == 1].min()) / 2  # notes (6.13)
    assert m.intercept_ == pytest.approx(b_613, abs=1e-6)


def test_random_selection_reaches_the_same_solution(svm_ring_data):
    X, y = svm_ring_data
    exact = SVC(C=1.0, gamma=0.5, tol=TOL).fit(X, y)
    simple = SVC(C=1.0, gamma=0.5, tol=1e-3, selection="random", seed=0).fit(X, y)
    assert simple.converged_
    assert simple.dual_objective_ == pytest.approx(exact.dual_objective_, rel=1e-3)
    assert np.mean(simple.predict(X) == exact.predict(X)) >= 0.98


def test_only_support_vectors_matter(rng, svm_ring_data):
    X, y = svm_ring_data
    m = SVC(C=1.0, gamma=0.5, tol=TOL).fit(X, y)
    sv = m.support_
    refit = SVC(C=1.0, gamma=0.5, tol=TOL).fit(X[sv], y[sv])
    X_new = rng.normal(size=(40, 2))
    np.testing.assert_allclose(refit.decision_function(X_new), m.decision_function(X_new),
                               atol=1e-6)


# ------------------------------------------------------------ behaviour


def test_bad_arguments_raise(svm_ring_data):
    X, y = svm_ring_data
    for kwargs in ({"C": 0.0}, {"tol": 0.0}, {"kernel": "sigmoid"}, {"selection": "greedy"}):
        with pytest.raises(ValueError):
            SVC(**kwargs)
    with pytest.raises(ValueError):
        SVC().fit(X[:3], [0, 1, 2])
    with pytest.raises(AttributeError):
        SVC().fit(X, y).coef_


def test_max_iter_warns(svm_ring_data):
    X, y = svm_ring_data
    with pytest.warns(RuntimeWarning, match="SMO stopped"):
        m = SVC(gamma=0.5, max_iter=5).fit(X, y)
    assert not m.converged_ and m.n_iter_ == 5


def test_labels_and_inputs(svm_ring_data):
    X, y = svm_ring_data
    labels = np.where(y == 1, "ring", "disc")
    X0 = X.copy()
    m = SVC(gamma=0.5).fit(X, labels)
    assert set(m.predict(X)) <= {"disc", "ring"}
    assert m.score(X, labels) > 0.8
    np.testing.assert_array_equal(X, X0)
