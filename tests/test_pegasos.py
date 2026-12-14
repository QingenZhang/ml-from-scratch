import numpy as np
import pytest
from sklearn.svm import SVC as SkSVC

from mlfs.svm.base import hinge_objective
from mlfs.svm.pegasos import PegasosSVM

C = 0.25


@pytest.fixture
def reference(svm_linear_data):
    """scikit-learn's exact linear SVM at C, and the matching Pegasos lambda = 1/(nC)."""
    X, y = svm_linear_data
    sk = SkSVC(kernel="linear", C=C, tol=1e-8).fit(X, y)
    lam = 1.0 / (len(y) * C)
    y_pm = np.where(y == 1, 1.0, -1.0)
    J_star = hinge_objective(X, y_pm, sk.coef_[0], sk.intercept_[0], lam)[0]
    return sk, lam, J_star


# ------------------------------------------------------- gradient check


def test_one_step_is_eta_times_the_subgradient(svm_linear_data):
    """With T = 1 (one epoch, batch = n) the step from 0 uses hinge_objective's subgradient."""
    X, y = svm_linear_data
    n = len(y)
    lam = 0.05
    m = PegasosSVM(alpha=lam, n_epochs=1, batch_size=n, project=False, seed=3).fit(X, y)
    idx = np.random.default_rng(3).integers(n, size=(1, n))[0]
    y_pm = np.where(y == 1, 1.0, -1.0)
    _, g_w, g_b = hinge_objective(X[idx], y_pm[idx], np.zeros(X.shape[1]), 0.0, lam)
    eta = 1.0 / lam
    np.testing.assert_allclose(m.coef_, -eta * g_w, atol=1e-12)
    assert m.intercept_ == pytest.approx(-eta * g_b, abs=1e-12)
    # from w = 0 every margin is 0 < 1, so the step is the closed form (1/(lambda k)) sum y_i x_i
    np.testing.assert_allclose(m.coef_, (y_pm[idx] @ X[idx]) / (lam * n), atol=1e-12)


# ---------------------------------------------------- scikit-learn


def test_matches_sklearn_svc(svm_linear_data, reference):
    X, y = svm_linear_data
    sk, lam, J_star = reference
    m = PegasosSVM(alpha=lam, n_epochs=100, seed=0).fit(X, y)
    assert m.objective(X, y) <= 1.01 * J_star
    assert np.max(np.abs(m.coef_ - sk.coef_[0])) < 0.05
    assert np.mean(m.predict(X) == sk.predict(X)) >= 0.98


# ------------------------------------------------------------ invariants


def test_projection_radius_holds(svm_linear_data, reference):
    X, y = svm_linear_data
    sk, lam, _ = reference
    radius = 1.0 / np.sqrt(lam)
    assert np.linalg.norm(sk.coef_[0]) <= radius  # the bound holds at the optimum
    for epochs in (1, 5):
        m = PegasosSVM(alpha=lam, n_epochs=epochs, seed=1).fit(X, y)
        assert np.linalg.norm(m.coef_) <= radius * (1 + 1e-12)


@pytest.mark.parametrize("average", [False, True])
def test_gap_shrinks_with_more_epochs(svm_linear_data, reference, average):
    X, y = svm_linear_data
    _, lam, J_star = reference
    short = PegasosSVM(alpha=lam, n_epochs=5, average=average, seed=0).fit(X, y)
    long = PegasosSVM(alpha=lam, n_epochs=100, average=average, seed=0).fit(X, y)
    assert long.objective(X, y) - J_star < short.objective(X, y) - J_star
    assert long.objective_history_.shape == (101,)
    assert long.objective_history_[0] == pytest.approx(1.0)  # J(0, 0) = mean hinge = 1
    assert long.objective_history_[-1] == pytest.approx(long.objective(X, y))
    assert long.n_iter_ == 100 * len(y)


# ------------------------------------------------------------ behaviour


@pytest.mark.parametrize("kwargs", [{"alpha": 0.0}, {"alpha": -1.0}, {"n_epochs": 0},
                                    {"batch_size": 0}, {"batch_size": 1.5}])
def test_bad_arguments_raise(kwargs):
    with pytest.raises(ValueError):
        PegasosSVM(**kwargs)


def test_seeded_labels_and_inputs(svm_linear_data):
    X, y = svm_linear_data
    labels = np.where(y == 1, "spam", "ham")
    X0 = X.copy()
    a = PegasosSVM(n_epochs=3, batch_size=8, seed=7).fit(X, labels)
    b = PegasosSVM(n_epochs=3, batch_size=8, seed=7).fit(X, labels)
    np.testing.assert_array_equal(a.coef_, b.coef_)
    assert set(a.predict(X)) <= {"ham", "spam"}
    assert a.score(X, labels) > 0.7
    np.testing.assert_array_equal(X, X0)
    with pytest.raises(ValueError):
        PegasosSVM().fit(X[:3], [0, 1, 2])
