import numpy as np
import pytest

from mlfs.linear.base import LinearModel, add_intercept, center_data, check_Xy


def test_check_Xy_copies_and_validates(rng):
    X, y = rng.normal(size=(5, 2)), rng.normal(size=5)
    Xc, yc = check_Xy(X, y)
    Xc[0, 0] = yc[0] = 99.0
    assert X[0, 0] != 99.0 and y[0] != 99.0
    with pytest.raises(ValueError):
        check_Xy(X[:, 0], y)
    with pytest.raises(ValueError):
        check_Xy(X, y[:, None])
    with pytest.raises(ValueError):
        check_Xy(X, y[:-1])


def test_add_intercept(rng):
    X = rng.normal(size=(4, 3))
    A = add_intercept(X)
    assert A.shape == (4, 4)
    np.testing.assert_array_equal(A[:, 0], 1.0)
    np.testing.assert_array_equal(A[:, 1:], X)
    B = add_intercept(X, fit_intercept=False)
    np.testing.assert_array_equal(B, X)
    assert B is not X


def test_center_data(rng):
    X, y = rng.normal(size=(30, 3)) + 2.0, rng.normal(size=30) - 1.0
    Xc, yc, x_mean, y_mean = center_data(X, y)
    np.testing.assert_allclose(Xc.mean(axis=0), 0.0, atol=1e-12)
    assert abs(yc.mean()) < 1e-12
    np.testing.assert_allclose(x_mean, X.mean(axis=0))
    assert y_mean == pytest.approx(y.mean())
    Xn, yn, xm, ym = center_data(X, y, fit_intercept=False)
    np.testing.assert_array_equal(Xn, X)
    np.testing.assert_array_equal(yn, y)
    np.testing.assert_array_equal(xm, 0.0)
    assert ym == 0.0


def test_linear_model_predict_and_score(rng):
    model = LinearModel()
    X = rng.normal(size=(10, 2))
    with pytest.raises(RuntimeError):
        model.predict(X)
    model.coef_, model.intercept_ = np.array([1.0, -2.0]), 0.5
    np.testing.assert_allclose(model.predict(X), X @ model.coef_ + 0.5)
    with pytest.raises(ValueError):
        model.predict(X[:, :1])
    assert model.score(X, X @ model.coef_ + 0.5) == 1.0
