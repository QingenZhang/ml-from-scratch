import numpy as np
import pytest

from mlfs.core.gradcheck import check_grad
from mlfs.core.metrics import log_loss
from mlfs.core.numerics import softmax
from mlfs.nn.modules import Linear, ReLU, SoftmaxCrossEntropy

TOL = 1e-7


def _onehot(idx, K):
    return np.eye(K)[idx]


# ------------------------------------------------------------------- Linear


def test_linear_forward_is_affine(rng):
    layer = Linear(5, 3, seed=1)
    layer.params["b"] = rng.normal(size=3)
    A = rng.normal(size=(7, 5))
    np.testing.assert_allclose(layer.forward(A), A @ layer.params["W"] + layer.params["b"])


def test_linear_gradcheck_input_and_params(rng):
    layer = Linear(5, 3, seed=1)
    layer.params["b"] = rng.normal(size=3)
    A = rng.normal(size=(7, 5))
    G = rng.normal(size=(7, 3))  # J = sum(G * out), so dJ/dout = G

    layer.forward(A)
    dA = layer.backward(G)
    dW, db = layer.grads["W"], layer.grads["b"]

    W0, b0 = layer.params["W"].copy(), layer.params["b"].copy()

    def J_of_A(a):
        return np.sum(G * (a @ W0 + b0))

    def J_of_W(w):
        return np.sum(G * (A @ w + b0))

    def J_of_b(b):
        return np.sum(G * (A @ W0 + b))

    assert check_grad(J_of_A, lambda _: dA, A, tol=TOL)
    assert check_grad(J_of_W, lambda _: dW, W0, tol=TOL)
    assert check_grad(J_of_b, lambda _: db, b0, tol=TOL)


# --------------------------------------------------------------------- ReLU


def _away_from_kink(rng, shape):
    Z = rng.normal(size=shape)
    return Z + 0.2 * np.sign(Z)  # |z| > 0.2


def test_relu_gradcheck(rng):
    Z = _away_from_kink(rng, (6, 4))
    G = rng.normal(size=(6, 4))
    relu = ReLU()
    relu.forward(Z)
    dZ = relu.backward(G)
    assert check_grad(lambda z: np.sum(G * np.maximum(z, 0)), lambda _: dZ, Z, tol=TOL)
    assert np.all(dZ[Z < 0] == 0)
    np.testing.assert_array_equal(dZ[Z > 0], G[Z > 0])


# --------------------------------------------------- softmax cross-entropy


def test_softmax_ce_matches_log_loss_and_closed_form_gradient(rng):
    n, K = 8, 4
    Z = rng.normal(size=(n, K))
    idx = rng.integers(0, K, n)
    loss = SoftmaxCrossEntropy()
    J = loss.forward(Z, idx)
    assert J == pytest.approx(log_loss(idx, softmax(Z, axis=1)), abs=1e-12)
    np.testing.assert_allclose(loss.backward(1.0), (softmax(Z, axis=1) - _onehot(idx, K)) / n,
                               atol=1e-12)
    np.testing.assert_allclose(loss.backward(3.0), 3.0 * loss.backward(1.0))


def test_softmax_ce_gradcheck(rng):
    n, K = 8, 4
    Z = rng.normal(size=(n, K))
    idx = rng.integers(0, K, n)
    loss = SoftmaxCrossEntropy()
    loss.forward(Z, idx)
    dZ = loss.backward()
    assert check_grad(lambda z: SoftmaxCrossEntropy().forward(z, idx), lambda _: dZ, Z, tol=TOL)


def test_softmax_ce_is_stable_for_large_logits():
    Z = np.array([[1000.0, 0.0, -1000.0], [0.0, 1000.0, 999.0]])
    idx = np.array([0, 2])
    loss = SoftmaxCrossEntropy()
    J = loss.forward(Z, idx)
    assert np.isfinite(J)
    assert J == pytest.approx(0.5 * np.log1p(np.e), rel=1e-12)  # row 2: -log(e^999/(e^1000+e^999))
    assert np.all(np.isfinite(loss.backward()))


# -------------------------------------------- chain: Algorithm 3 by hand


def test_chain_gradcheck_through_two_layers(rng):
    n, p, m, K = 10, 4, 6, 3
    X = rng.normal(size=(n, p))
    idx = rng.integers(0, K, n)
    l1, relu, l2 = Linear(p, m, seed=2), ReLU(), Linear(m, K, seed=3)
    l1.params["b"] = rng.normal(size=m)
    l2.params["b"] = rng.normal(size=K)
    loss = SoftmaxCrossEntropy()
    assert np.abs(X @ l1.params["W"] + l1.params["b"]).min() > 1e-4  # away from the kink

    def J(x, W1, b1, W2, b2):
        h = np.maximum(x @ W1 + b1, 0)
        return SoftmaxCrossEntropy().forward(h @ W2 + b2, idx)

    loss.forward(l2.forward(relu.forward(l1.forward(X))), idx)
    dX = l1.backward(relu.backward(l2.backward(loss.backward(1.0))))
    base = dict(x=X, W1=l1.params["W"], b1=l1.params["b"], W2=l2.params["W"], b2=l2.params["b"])
    analytic = dict(x=dX, W1=l1.grads["W"], b1=l1.grads["b"], W2=l2.grads["W"], b2=l2.grads["b"])
    for name, value in base.items():
        f = lambda v, name=name: J(**{**base, name: v})
        result = check_grad(f, lambda _, name=name: analytic[name], value, tol=TOL)
        assert result, (name, result)


# ---------------------------------------------------------------- behaviour


def test_backward_before_forward_raises():
    with pytest.raises(RuntimeError):
        Linear(2, 2).backward(np.ones((1, 2)))
    with pytest.raises(RuntimeError):
        ReLU().backward(np.ones((1, 2)))
    with pytest.raises(RuntimeError):
        SoftmaxCrossEntropy().backward()


def test_bad_inputs_raise():
    with pytest.raises(ValueError):
        Linear(0, 3)
    with pytest.raises(ValueError):
        Linear(2, 3, init="xavier")
    with pytest.raises(ValueError):
        Linear(2, 3).forward(np.ones((4, 3)))
    loss = SoftmaxCrossEntropy()
    with pytest.raises(ValueError):
        loss.forward(np.ones((4, 3)), np.array([0, 1, 2]))
    with pytest.raises(ValueError):
        loss.forward(np.ones((3, 3)), np.array([0, 1, 3]))
    with pytest.raises(ValueError):
        loss.forward(np.ones((3, 3)), np.array([0.0, 1.0, 2.0]))


def test_he_init_scale_and_seed():
    layer = Linear(500, 400, seed=0)
    assert layer.params["W"].std() == pytest.approx(np.sqrt(2 / 500), rel=0.02)
    np.testing.assert_array_equal(layer.params["b"], 0)
    np.testing.assert_array_equal(layer.params["W"], Linear(500, 400, seed=0).params["W"])
    np.testing.assert_array_equal(Linear(3, 2, init="zeros").params["W"], 0)


def test_inputs_not_modified_and_grads_overwritten(rng):
    A = rng.normal(size=(5, 3))
    A0 = A.copy()
    layer = Linear(3, 2, seed=0)
    layer.forward(A)
    layer.backward(np.ones((5, 2)))
    first = {k: v.copy() for k, v in layer.grads.items()}
    layer.backward(np.ones((5, 2)))
    for k in first:
        np.testing.assert_array_equal(layer.grads[k], first[k])  # not accumulated
    layer.zero_grad()
    assert all(np.all(g == 0) and g.shape == layer.params[k].shape
               for k, g in layer.grads.items())
    np.testing.assert_array_equal(A, A0)
