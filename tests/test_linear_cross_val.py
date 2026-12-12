"""Every Module 1 model plugs into core.splits.cross_val_score."""
import numpy as np
import pytest
from sklearn.linear_model import LinearRegression as SkLinearRegression
from sklearn.model_selection import KFold as SkKFold

from mlfs.core.metrics import r2_score
from mlfs.core.splits import cross_val_score
from mlfs.linear import (Lasso, LinearRegression, LMSRegressor,
                         LocallyWeightedRegression, Ridge)

MODELS = [LinearRegression(), LMSRegressor(lr=0.5, tol=1e-10), Ridge(1e-8),
          Lasso(1e-8, tol=1e-12, max_iter=100000), LocallyWeightedRegression(tau=1e6)]


@pytest.mark.parametrize("model", MODELS, ids=lambda m: type(m).__name__)
def test_cross_val_score_matches_sklearn_ols(reg_data, model):
    X, y, _ = reg_data
    ours = cross_val_score(model, X, y, r2_score, n_splits=5, shuffle=False)
    ref = [SkLinearRegression().fit(X[tr], y[tr]).score(X[te], y[te])
           for tr, te in SkKFold(5).split(X)]
    np.testing.assert_allclose(ours, ref, atol=1e-5)
