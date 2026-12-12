"""mlfs.linear: Module 1, linear regression."""

from mlfs.linear.lms import LMSRegressor, squared_loss_objective
from mlfs.linear.lwr import LocallyWeightedRegression, lwr_weights
from mlfs.linear.ols import (LinearModel, LinearRegression, center_data, solve_normal,
                             solve_qr, solve_svd)

__all__ = [
    "LinearModel", "LinearRegression", "center_data",
    "solve_normal", "solve_qr", "solve_svd",
    "LMSRegressor", "squared_loss_objective",
    "LocallyWeightedRegression", "lwr_weights",
]
