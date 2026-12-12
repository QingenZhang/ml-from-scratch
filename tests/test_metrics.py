import numpy as np
import pytest
from sklearn import metrics as skm

from mlfs.core.metrics import accuracy_score, log_loss, mean_squared_error, r2_score


def test_accuracy_matches_sklearn(rng):
    y, yhat = rng.integers(0, 3, 50), rng.integers(0, 3, 50)
    assert np.isclose(accuracy_score(y, yhat), skm.accuracy_score(y, yhat), atol=1e-12)
    assert accuracy_score(y, y) == 1.0


def test_accuracy_works_with_string_labels():
    assert accuracy_score(["a", "b", "c", "a"], ["a", "b", "a", "a"]) == 0.75


def test_binary_log_loss_matches_sklearn(rng):
    y = rng.integers(0, 2, 100)
    p = rng.uniform(0.05, 0.95, 100)
    assert np.isclose(log_loss(y, p), skm.log_loss(y, p), atol=1e-12)


def test_multiclass_log_loss_matches_sklearn(rng):
    y = rng.integers(0, 4, 100)
    P = rng.uniform(0.1, 1.0, (100, 4))
    P /= P.sum(axis=1, keepdims=True)
    assert np.isclose(log_loss(y, P), skm.log_loss(y, P, labels=range(4)), atol=1e-12)


def test_binary_and_two_column_log_loss_agree(rng):
    y = rng.integers(0, 2, 30)
    p = rng.uniform(0.01, 0.99, 30)
    assert np.isclose(log_loss(y, p), log_loss(y, np.column_stack([1 - p, p])))


def test_confident_wrong_answer_is_finite():
    loss = log_loss([1, 0], [0.0, 1.0])
    assert np.isfinite(loss) and np.isclose(loss, -np.log(1e-15))


def test_log_loss_rejects_bad_labels():
    with pytest.raises(ValueError):
        log_loss([0, 2], [0.3, 0.6])  # binary needs labels in {0, 1}
    with pytest.raises(ValueError):
        log_loss([0.5, 1], [0.3, 0.6])


def test_mse_and_r2_match_sklearn(rng):
    y = rng.normal(size=40)
    yhat = y + 0.3 * rng.normal(size=40)
    assert np.isclose(mean_squared_error(y, yhat), skm.mean_squared_error(y, yhat),
                      atol=1e-12)
    assert np.isclose(r2_score(y, yhat), skm.r2_score(y, yhat), atol=1e-12)


def test_r2_reference_points(rng):
    y = rng.normal(size=20)
    assert r2_score(y, y) == 1.0
    assert np.isclose(r2_score(y, np.full_like(y, y.mean())), 0.0, atol=1e-15)
    assert r2_score(y, -y) < 0


def test_r2_constant_target_follows_sklearn():
    y = np.ones(5)
    assert r2_score(y, y) == skm.r2_score(y, y) == 1.0
    assert r2_score(y, y + 0.1) == skm.r2_score(y, y + 0.1) == 0.0


@pytest.mark.parametrize("metric", [accuracy_score, mean_squared_error, r2_score])
def test_mismatched_or_empty_inputs_raise(metric):
    with pytest.raises(ValueError):
        metric([1, 2, 3], [1, 2])
    with pytest.raises(ValueError):
        metric([], [])
    with pytest.raises(ValueError):
        metric(np.ones((2, 2)), np.ones((2, 2)))


@pytest.mark.parametrize("metric", [accuracy_score, mean_squared_error, r2_score])
def test_column_prediction_raises(metric):
    # An (n, 1) prediction must not broadcast against (n,) into an (n, n) matrix.
    y = np.array([1.0, 2.0, 3.0])
    with pytest.raises(ValueError, match="1-d"):
        metric(y, y[:, None])
