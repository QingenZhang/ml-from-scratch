"""mlfs.linear: Module 1, linear regression."""

from mlfs.linear.base import (LinearModel, add_intercept, center_data, check_Xy,
                              solve_svd)
from mlfs.linear.lasso import Lasso, alpha_max, lasso_path, soft_threshold
from mlfs.linear.lms import LMSRegressor, squared_loss_objective
from mlfs.linear.lwr import LocallyWeightedRegression, lwr_weights
from mlfs.linear.ols import LinearRegression, solve_normal, solve_qr
from mlfs.linear.ridge import Ridge, ridge_solve

__all__ = [
    "LinearModel", "check_Xy", "add_intercept", "center_data",
    "LinearRegression",
    "solve_normal", "solve_qr", "solve_svd",
    "LMSRegressor", "squared_loss_objective",
    "LocallyWeightedRegression", "lwr_weights",
    "Ridge", "ridge_solve",
    "Lasso", "lasso_path", "alpha_max", "soft_threshold",
]
