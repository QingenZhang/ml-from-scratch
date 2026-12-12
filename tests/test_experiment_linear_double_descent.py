import importlib.util
from pathlib import Path

import numpy as np

_path = Path(__file__).resolve().parents[1] / "experiments" / "linear_double_descent.py"
_spec = importlib.util.spec_from_file_location("linear_double_descent", _path)
dd = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dd)

N = 40


def test_peak_at_interpolation_threshold_and_ridge_removes_it():
    ps = [N // 2, N, 4 * N]
    c = dd.double_descent_curves(ps, alphas=(0.0, 10.0), n_trials=5, seed=0,
                                 n_train=N, n_test=500, n_features=4 * N)
    assert c["test_mse"].shape == c["coef_norm"].shape == (2, 3)
    mse, norm = c["test_mse"][0], c["coef_norm"][0]
    assert mse[1] > mse[0] and mse[1] > mse[2]   # peak, then second descent
    assert np.argmax(norm) == 1
    assert c["test_mse"][1, 1] < mse[1]          # ridge tames the peak
