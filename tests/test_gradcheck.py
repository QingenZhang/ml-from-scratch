import numpy as np
import pytest

from mlfs.core.gradcheck import check_grad, check_grads, numerical_grad, rel_error


def test_numerical_grad_of_quadratic(rng):
    A = rng.normal(size=(5, 5))
    A = A @ A.T
    b = rng.normal(size=5)
    x = rng.normal(size=5)
    f = lambda x: 0.5 * x @ A @ x - b @ x
    np.testing.assert_allclose(numerical_grad(f, x), A @ x - b, rtol=1e-7, atol=1e-8)


def test_correct_gradient_passes(rng):
    x = rng.normal(size=4)
    result = check_grad(lambda x: np.sum(np.sin(x) * x**2),
                        lambda x: np.cos(x) * x**2 + 2 * x * np.sin(x), x)
    assert result
    assert result.rel_error < 1e-8


def test_wrong_gradient_fails_and_points_at_the_bad_entry(rng):
    x = rng.normal(size=6)
    def bad_grad(x):
        g = 2 * x
        g[3] *= 1.01  # a 1% error in one coordinate
        return g
    result = check_grad(lambda x: np.sum(x**2), bad_grad, x)
    assert not result
    assert result.rel_error > 1e-4
    assert result.worst_index == (3,)


@pytest.mark.parametrize("order", ["C", "F"])
def test_matrix_shaped_parameters(rng, order):
    X = rng.normal(size=(10, 3))
    Y = rng.normal(size=(10, 2))
    W = rng.normal(size=(3, 2)).copy(order=order)
    f = lambda W: 0.5 * np.sum((X @ W - Y) ** 2)
    g = lambda W: X.T @ (X @ W - Y)
    result = check_grad(f, g, W)
    assert result and result.numeric.shape == (3, 2)


def test_logistic_loss_gradient(rng):
    X = rng.normal(size=(50, 3))
    y = (rng.random(50) < 0.5).astype(float)
    def f(w):
        z = X @ w
        return np.mean(np.logaddexp(0, z) - y * z)
    def g(w):
        return X.T @ (1 / (1 + np.exp(-X @ w)) - y) / len(y)
    assert check_grad(f, g, rng.normal(size=3))


def test_input_is_not_modified(rng):
    x = rng.normal(size=3)
    x_before = x.copy()
    check_grad(lambda x: np.sum(x**3), lambda x: 3 * x**2, x)
    np.testing.assert_array_equal(x, x_before)


def test_shape_mismatch_raises():
    with pytest.raises(ValueError):
        check_grad(lambda x: np.sum(x**2), lambda x: 2 * x[:-1], np.ones(3))


def test_rel_error_edge_cases():
    assert rel_error(np.zeros(3), np.zeros(3)) == 0.0
    assert rel_error(np.ones(3), -np.ones(3)) == pytest.approx(1.0)


def test_check_grads_over_named_parameters(rng):
    X = rng.normal(size=(20, 4))
    y = rng.normal(size=20)
    params = {"w": rng.normal(size=4), "b": np.array(0.3)}
    def loss(p):
        return 0.5 * np.mean((X @ p["w"] + p["b"] - y) ** 2)
    def grads(p):
        r = X @ p["w"] + p["b"] - y
        return {"w": X.T @ r / len(y), "b": np.array(r.mean())}
    results = check_grads(loss, grads, params)
    assert set(results) == {"w", "b"} and all(results.values())

    def wrong_bias(p):
        out = grads(p)
        out["b"] = 2 * out["b"]
        return out
    results = check_grads(loss, wrong_bias, params)
    assert results["w"] and not results["b"]
