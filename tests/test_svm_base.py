import numpy as np
import pytest

from mlfs.core.gradcheck import check_grad
from mlfs.core.kernels import polynomial_kernel, rbf_kernel
from mlfs.svm.base import MarginClassifier, hinge_objective, kernel_function


class FixedLinear(MarginClassifier):
    """Score x[0] - 1: enough to test labels and prediction."""

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        self._encode(y, X.shape[0])
        self.n_features_in_ = X.shape[1]
        return self

    def _decision(self, X):
        return X[:, 0] - 1.0


def _away_from_kinks(rng, X, y, p):
    while True:
        w, b = rng.normal(size=p), float(rng.normal())
        if np.min(np.abs(y * (X @ w + b) - 1.0)) > 1e-3:
            return w, b


# ------------------------------------------------------- gradient check


@pytest.mark.parametrize("alpha", [0.0, 0.3])
def test_hinge_subgradient_matches_numerical_gradient(rng, alpha):
    n, p = 50, 4
    X = rng.normal(size=(n, p))
    y = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    w, b = _away_from_kinks(rng, X, y, p)
    theta = np.append(w, b)

    def f(t):
        return hinge_objective(X, y, t[:-1], t[-1], alpha)[0]

    def g(t):
        _, gw, gb = hinge_objective(X, y, t[:-1], t[-1], alpha)
        return np.append(gw, gb)

    assert check_grad(f, g, theta, tol=1e-7)


def test_hinge_by_hand():
    X = np.array([[-1.0], [0.0], [1.0], [2.0]])
    y = np.ones(4)
    w, b = np.array([1.0]), 0.0  # margins -1, 0, 1, 2
    J, gw, gb = hinge_objective(X, y, w, b, alpha=0.5)
    assert J == pytest.approx((2 + 1 + 0 + 0) / 4 + 0.25 * 1.0)
    # only the margins below 1 (rows 0 and 1) count; the kink at 1 adds nothing
    np.testing.assert_allclose(gw, 0.5 * w - (-1.0 + 0.0) / 4)
    assert gb == pytest.approx(-2 / 4)


def test_hinge_scales_to_the_notes_primal(rng):
    n, p, C = 30, 3, 2.5
    X = rng.normal(size=(n, p))
    y = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    w, b = rng.normal(size=p), 0.3
    xi = np.maximum(0.0, 1.0 - y * (X @ w + b))
    primal = 0.5 * w @ w + C * xi.sum()  # notes 6.7
    J = hinge_objective(X, y, w, b, alpha=1.0 / (n * C))[0]
    assert n * C * J == pytest.approx(primal)


# --------------------------------------------------------------- labels


def test_labels_map_to_minus_and_plus_one():
    X = np.array([[0.0], [2.0], [1.0]])
    m = FixedLinear()
    y_pm = m._encode(["yes", "no", "yes"], 3)
    np.testing.assert_array_equal(m.classes_, ["no", "yes"])
    np.testing.assert_array_equal(y_pm, [1.0, -1.0, 1.0])
    m.fit(X, ["yes", "no", "yes"])
    # scores -1, 1, 0: the tie goes to classes_[0]
    np.testing.assert_array_equal(m.predict(X), ["no", "yes", "no"])
    assert m.score(X, ["no", "yes", "no"]) == 1.0


@pytest.mark.parametrize("y", [[0, 0, 0], [0, 1, 2]])
def test_needs_exactly_two_classes(y):
    with pytest.raises(ValueError, match="2 classes"):
        FixedLinear().fit(np.zeros((3, 1)), y)


def test_mismatched_lengths_raise():
    with pytest.raises(ValueError, match="rows"):
        FixedLinear().fit(np.zeros((3, 1)), [0, 1])


# -------------------------------------------------------------- kernels


def test_kernel_function_binds_only_what_each_kernel_takes(rng):
    X = rng.normal(size=(6, 3))
    np.testing.assert_allclose(kernel_function("rbf", gamma=0.3)(X), rbf_kernel(X, gamma=0.3))
    np.testing.assert_allclose(kernel_function("linear", gamma=0.3, coef0=5.0)(X), X @ X.T)
    np.testing.assert_allclose(kernel_function("poly", gamma=0.5, degree=2, coef0=2.0)(X),
                               polynomial_kernel(X, degree=2, gamma=0.5, coef0=2.0))

    def k(A, B=None):
        return A @ (A if B is None else B).T

    assert kernel_function(k) is k
    with pytest.raises(ValueError, match="unknown kernel"):
        kernel_function("sigmoid")


# ------------------------------------------------------------ behaviour


def test_unfitted_and_bad_inputs():
    m = FixedLinear()
    with pytest.raises(RuntimeError):
        m.predict(np.zeros((2, 1)))
    m.fit(np.zeros((2, 1)), [0, 1])
    with pytest.raises(ValueError):
        m.predict(np.zeros((2, 3)))
    with pytest.raises(ValueError):
        m.score(np.zeros((2, 1)), [0, 7])
