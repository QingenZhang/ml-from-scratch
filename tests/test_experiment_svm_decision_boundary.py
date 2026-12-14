import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "svm_decision_boundary.py"
_spec = importlib.util.spec_from_file_location("svm_decision_boundary", _path)
ex = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ex
_spec.loader.exec_module(ex)


def test_ring_data_shapes(rng):
    X, y = ex.ring_data(300, rng=rng)
    assert X.shape == (300, 2) and y.shape == (300,)
    assert set(np.unique(y)) == {0, 1}
    r = np.linalg.norm(X, axis=1)
    assert r[y == 0].mean() < r[y == 1].mean()


def test_fit_grid_order_and_fields(rng):
    X, y = ex.ring_data(60, rng=rng)
    Xt, yt = ex.ring_data(200, rng=rng)
    res = ex.fit_grid(X, y, Xt, yt, gammas=(0.5, 2.0), Cs=(0.1, 10.0))
    assert [(r["gamma"], r["C"]) for r in res] == [(0.5, 0.1), (0.5, 10.0), (2.0, 0.1), (2.0, 10.0)]
    for r in res:
        assert 0 <= r["train_error"] <= 1 and 0 <= r["test_error"] <= 1
        assert r["n_sv"] == len(r["model"].support_)
    for g in range(2):  # smaller C: a softer margin, at least as many support vectors
        assert res[2 * g]["n_sv"] >= res[2 * g + 1]["n_sv"]


def test_plot_writes_png(tmp_path, rng):
    pytest.importorskip("matplotlib")
    X, y = ex.ring_data(40, rng=rng)
    res = ex.fit_grid(X, y, X, y, gammas=(1.0,), Cs=(1.0, 10.0))
    path = tmp_path / "fig.png"
    ex.plot(res, X, y, path)
    assert path.stat().st_size > 0
