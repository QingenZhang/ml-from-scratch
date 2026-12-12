"""mlfs.core: shared utilities used by every module."""

from mlfs.core.gradcheck import check_grad, check_grads, numerical_grad, rel_error
from mlfs.core.kernels import (linear_kernel, make_kernel, polynomial_kernel,
                               rbf_kernel, squared_distances)
from mlfs.core.metrics import accuracy_score, log_loss, mean_squared_error, r2_score
from mlfs.core.numerics import (cho_solve, cholesky, cholesky_solve, log_sigmoid,
                                log_softmax, logsumexp, sigmoid, softmax,
                                solve_triangular)
from mlfs.core.optim import SGD, GradientDescent, Newton, Objective, OptimResult
from mlfs.core.splits import KFold, cross_val_score, train_test_split
from mlfs.core.validation import add_intercept, check_X, check_Xy, encode_labels

__all__ = [
    "check_grad", "check_grads", "numerical_grad", "rel_error",
    "Objective", "OptimResult", "GradientDescent", "SGD", "Newton",
    "logsumexp", "sigmoid", "log_sigmoid", "softmax", "log_softmax",
    "cholesky", "solve_triangular", "cho_solve", "cholesky_solve",
    "accuracy_score", "log_loss", "mean_squared_error", "r2_score",
    "train_test_split", "KFold", "cross_val_score",
    "squared_distances", "linear_kernel", "polynomial_kernel", "rbf_kernel",
    "make_kernel",
    "check_X", "check_Xy", "add_intercept", "encode_labels",
]
