import warnings

import numpy as np
import pytest

from mlfs.generative.base import GenerativeClassifier


class UnitGaussian(GenerativeClassifier):
    """p(x | y = k) = N(x; mu_k, I): small enough to check by hand."""

    def _fit_conditional(self, X, idx):
        self.means_ = np.stack([X[idx == k].mean(axis=0) for k in range(len(self.classes_))])

    def _conditional_log_likelihood(self, X):
        sq = ((X[:, None, :] - self.means_[None]) ** 2).sum(axis=2)
        return -0.5 * sq - 0.5 * X.shape[1] * np.log(2 * np.pi)


class Impossible(UnitGaussian):
    """Every class has zero likelihood: the notes' 0/0."""

    def _conditional_log_likelihood(self, X):
        return np.full((X.shape[0], len(self.classes_)), -np.inf)


@pytest.fixture
def blobs(rng):
    n = 90
    y = np.repeat([0, 1, 2], n // 3)
    X = rng.normal(size=(n, 2)) + np.array([[0, 0], [2, 0], [0, 2]])[y]
    return X, y


def _density(X, means, priors):
    sq = ((X[:, None, :] - means[None]) ** 2).sum(axis=2)
    return np.exp(-0.5 * sq) / (2 * np.pi) ** (X.shape[1] / 2) * priors


def test_bayes_rule_matches_direct_computation(blobs):
    X, y = blobs
    m = UnitGaussian().fit(X, y)
    joint = _density(X, m.means_, m.priors_)
    np.testing.assert_allclose(m.predict_proba(X), joint / joint.sum(axis=1, keepdims=True),
                               rtol=1e-12)
    np.testing.assert_allclose(m.predict_joint_log_proba(X), np.log(joint), rtol=1e-12)
    np.testing.assert_allclose(m.predict_proba(X).sum(axis=1), 1.0)
    np.testing.assert_array_equal(m.predict(X), np.argmax(m.predict_proba(X), axis=1))


def test_log_space_survives_underflow(blobs):
    X, y = blobs
    m = UnitGaussian().fit(X, y)
    far = np.array([[1000.0, 1000.0]])
    assert np.all(_density(far, m.means_, m.priors_) == 0)  # direct Bayes rule: 0/0
    P = m.predict_proba(far)
    assert np.all(np.isfinite(P))
    jll = m.predict_joint_log_proba(far)
    expected = np.exp(jll - jll.max())
    np.testing.assert_allclose(P, expected / expected.sum(), rtol=1e-10)


def test_priors_fitted_and_given(blobs):
    X, y = blobs
    y = y.copy()
    y[:5] = 1  # unequal classes
    m = UnitGaussian().fit(X, y)
    np.testing.assert_allclose(m.priors_, m.class_count_ / len(y))
    np.testing.assert_array_equal(m.class_count_, np.bincount(y))
    given = np.array([0.5, 0.3, 0.2])
    g = UnitGaussian(priors=given).fit(X, y)
    np.testing.assert_array_equal(g.priors_, given)
    shift = g.predict_joint_log_proba(X) - m.predict_joint_log_proba(X)
    np.testing.assert_allclose(shift, np.broadcast_to(np.log(given / m.priors_), shift.shape))
    for bad in ([0.5, 0.5], [0.0, 0.5, 0.5], [0.3, 0.3, 0.3]):
        with pytest.raises(ValueError):
            UnitGaussian(priors=bad).fit(X, y)


def test_log_likelihood_is_mean_joint_at_true_class(blobs):
    X, y = blobs
    m = UnitGaussian().fit(X, y)
    jll = m.predict_joint_log_proba(X)
    assert m.log_likelihood(X, y) == pytest.approx(jll[np.arange(len(y)), y].mean())


def test_all_minus_inf_rows_give_nan_without_warning(blobs):
    X, y = blobs
    m = Impossible().fit(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        P = m.predict_proba(X[:3])
    assert np.all(np.isnan(P))
    np.testing.assert_array_equal(m.predict(X[:3]), m.classes_[0])


def test_string_labels_and_errors(blobs):
    X, y = blobs
    labels = np.array(["cat", "dog", "emu"])[y]
    X0, l0 = X.copy(), labels.copy()
    m = UnitGaussian().fit(X, labels)
    np.testing.assert_array_equal(m.classes_, ["cat", "dog", "emu"])
    assert m.predict(X).dtype.kind == "U"
    assert m.score(X, labels) > 0.6
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(labels, l0)
    with pytest.raises(ValueError):
        m.score(X[:2], ["cat", "yak"])
    with pytest.raises(ValueError):
        m.predict(X[:, :1])
    with pytest.raises(ValueError):
        UnitGaussian().fit(X, np.zeros(len(X)))  # one class
    with pytest.raises(ValueError):
        UnitGaussian().fit(X, y[:-1])
    with pytest.raises(RuntimeError):
        UnitGaussian().predict(X)
