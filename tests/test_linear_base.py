import numpy as np
import pytest

from mlfs.linear import (Lasso, LinearRegression, LMSRegressor,
                         LocallyWeightedRegression, Ridge)
from mlfs.linear.base import LinearModel, center_data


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


MODELS = [LinearRegression, LMSRegressor, Ridge, Lasso, LocallyWeightedRegression]


@pytest.mark.parametrize("cls", MODELS, ids=lambda c: c.__name__)
def test_models_reject_nan_and_empty_input(rng, cls):
    # The shared core.validation check fails first, with a clear message,
    # instead of an SVD or Cholesky failure deep inside the solver.
    X, y = rng.normal(size=(20, 3)), rng.normal(size=20)
    Xnan = X.copy()
    Xnan[0, 0] = np.nan
    with pytest.raises(ValueError, match="NaN"):
        cls().fit(Xnan, y)
    with pytest.raises(ValueError, match="no rows"):
        cls().fit(X[:0], y[:0])
    model = cls().fit(X, y)
    with pytest.raises(ValueError, match="NaN"):
        model.predict(Xnan)
