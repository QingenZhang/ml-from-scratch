import warnings

import numpy as np
import pytest

from mlfs.core.gradcheck import check_grads
from mlfs.nn.mlp import MLPClassifier

TOL = 1e-7


def _small_problem(rng, n=20, p=4, K=3):
    X = rng.normal(size=(n, p))
    idx = rng.integers(0, K, n)
    idx[:K] = np.arange(K)
    return X, idx


def _random_params(model, rng, p, K):
    params = model.init_params(p, K)
    return {k: v + 0.1 * rng.normal(size=v.shape) for k, v in params.items()}  # nonzero biases


def _min_preactivation(params, X):
    """Smallest |z| over every hidden pre-activation, to stay off the ReLU kink."""
    h, smallest, k = X, np.inf, 1
    while f"W{k + 1}" in params:
        z = h @ params[f"W{k}"] + params[f"b{k}"]
        smallest = min(smallest, np.abs(z).min())
        h, k = np.maximum(z, 0), k + 1
    return smallest


# ------------------------------------------------------------ gradient check


@pytest.mark.parametrize("hidden", [(6,), (6, 5)])
@pytest.mark.parametrize("alpha", [0.0, 0.1])
def test_gradcheck_every_parameter(rng, hidden, alpha):
    X, idx = _small_problem(rng)
    model = MLPClassifier(hidden_sizes=hidden, alpha=alpha, seed=1)
    params = _random_params(model, rng, X.shape[1], 3)
    assert _min_preactivation(params, X) > 1e-4
    results = check_grads(lambda P: model.loss_and_grad(P, X, idx)[0],
                          lambda P: model.loss_and_grad(P, X, idx)[1],
                          params, tol=TOL)
    assert set(results) == {f"{t}{k}" for k in range(1, len(hidden) + 2) for t in "Wb"}
    for name, result in results.items():
        assert result, (name, result)


def test_penalty_adds_half_alpha_squared_weights_not_biases(rng):
    X, idx = _small_problem(rng)
    plain = MLPClassifier(hidden_sizes=(5,), alpha=0.0, seed=0)
    params = plain.init_params(4, 3)
    params["b1"] += 1.0
    J0, g0 = plain.loss_and_grad(params, X, idx)
    pen = MLPClassifier(hidden_sizes=(5,), alpha=0.3, seed=0)
    pen.init_params(4, 3)
    J1, g1 = pen.loss_and_grad(params, X, idx)
    sq = np.sum(params["W1"] ** 2) + np.sum(params["W2"] ** 2)
    assert J1 == pytest.approx(J0 + 0.15 * sq, abs=1e-12)
    np.testing.assert_allclose(g1["W1"], g0["W1"] + 0.3 * params["W1"], atol=1e-12)
    np.testing.assert_array_equal(g1["b1"], g0["b1"])


# ------------------------------------------- agreement with scikit-learn


def test_forward_pass_matches_sklearn(rng):
    from sklearn.metrics import log_loss as sk_log_loss
    from sklearn.neural_network import MLPClassifier as SkMLP

    X, idx = _small_problem(rng, n=40)
    model = MLPClassifier(hidden_sizes=(7, 5), seed=0)
    params = _random_params(model, rng, 4, 3)
    model.fit(X, idx)  # sets classes_ and n_features_in_; replace its weights below
    model.params_ = params

    sk = SkMLP(hidden_layer_sizes=(7, 5), activation="relu", max_iter=1, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sk.fit(X, idx)
    sk.coefs_ = [params["W1"], params["W2"], params["W3"]]
    sk.intercepts_ = [params["b1"], params["b2"], params["b3"]]

    np.testing.assert_allclose(model.predict_proba(X), sk.predict_proba(X), atol=1e-12)
    J, _ = model.loss_and_grad(params, X, idx)
    assert J == pytest.approx(sk_log_loss(idx, sk.predict_proba(X)), abs=1e-12)


# ---------------------------------------------------------------- training


def test_training_lowers_the_loss(multi_data):
    X, y = multi_data
    model = MLPClassifier(hidden_sizes=(16,), lr=0.05, n_epochs=20).fit(X, y)
    assert model.loss_curve_[-1] < 0.8 * model.loss_curve_[0]
    full = MLPClassifier(hidden_sizes=(16,), lr=0.05, momentum=0.0,
                         batch_size=len(y), n_epochs=50).fit(X, y)
    assert np.all(np.diff(full.loss_curve_) <= 1e-12)


def test_learns_a_nonlinear_boundary(rng):
    n = 400
    X = rng.normal(size=(n, 2))
    y = (np.linalg.norm(X, axis=1) > 1.18).astype(int)  # circles: about half each side
    net = MLPClassifier(hidden_sizes=(32,), lr=0.05, n_epochs=100, batch_size=32).fit(X, y)
    assert net.score(X, y) > 0.95
    linear = MLPClassifier(hidden_sizes=(), lr=0.05, n_epochs=30, batch_size=32).fit(X, y)
    assert linear.score(X, y) < 0.7


def test_digits_test_accuracy():
    from sklearn.datasets import load_digits

    from mlfs.core.splits import train_test_split

    X, y = load_digits(return_X_y=True)
    X = X / 16.0
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.25, seed=0)
    model = MLPClassifier(hidden_sizes=(64,), lr=0.05, n_epochs=30, batch_size=32).fit(X_tr, y_tr)
    assert model.score(X_te, y_te) > 0.95


# --------------------------------------------------------------- behaviour


def test_same_seed_same_fit(multi_data):
    X, y = multi_data
    a = MLPClassifier(hidden_sizes=(8,), n_epochs=3, seed=5).fit(X, y)
    b = MLPClassifier(hidden_sizes=(8,), n_epochs=3, seed=5).fit(X, y)
    for k in a.params_:
        np.testing.assert_array_equal(a.params_[k], b.params_[k])
    assert len(a.loss_curve_) == 4 and a.n_iter_ == 3


def test_string_labels_and_proba(multi_data):
    X, y = multi_data
    labels = np.array(["ant", "bee", "cat", "dog"])[y]
    model = MLPClassifier(hidden_sizes=(8,), n_epochs=3).fit(X, labels)
    assert set(model.predict(X)) <= set(labels)
    np.testing.assert_allclose(model.predict_proba(X).sum(axis=1), 1.0)
    assert 0 <= model.score(X, labels) <= 1
    with pytest.raises(ValueError):
        model.score(X[:2], np.array(["ant", "eel"]))


@pytest.mark.parametrize("kwargs", [
    dict(hidden_sizes=(0,)), dict(hidden_sizes=(2.5,)), dict(alpha=-1.0), dict(lr=0.0),
    dict(momentum=1.0), dict(batch_size=0), dict(n_epochs=0),
])
def test_bad_hyperparameters_raise(multi_data, kwargs):
    X, y = multi_data
    with pytest.raises(ValueError):
        MLPClassifier(**kwargs).fit(X, y)


def test_errors(multi_data):
    X, y = multi_data
    with pytest.raises(RuntimeError):
        MLPClassifier().predict(X)
    with pytest.raises(ValueError):
        MLPClassifier(n_epochs=1).fit(X, np.zeros(len(y)))
    with pytest.raises(ValueError):
        MLPClassifier(n_epochs=1).fit(X, y[:-1])
    model = MLPClassifier(hidden_sizes=(4,), n_epochs=1).fit(X, y)
    with pytest.raises(ValueError):
        model.predict(X[:, :3])
    with pytest.raises(ValueError):
        model.loss_and_grad({"W1": model.params_["W1"]}, X, y)


def test_inputs_not_modified(multi_data):
    X, y = multi_data
    X0, y0 = X.copy(), y.copy()
    model = MLPClassifier(hidden_sizes=(4,), n_epochs=1).fit(X, y)
    model.predict_proba(X)
    np.testing.assert_array_equal(X, X0)
    np.testing.assert_array_equal(y, y0)
