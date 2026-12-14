import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "mixture_kmeans.py"
_spec = importlib.util.spec_from_file_location("mixture_kmeans", _path)
ex = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ex
_spec.loader.exec_module(ex)


def test_blob_grid_shapes(rng):
    X, y = ex.blob_grid(n_per=50, rng=rng)
    assert X.shape == (450, 2) and y.shape == (450,)
    assert set(np.unique(y)) == set(range(9))
    grid = np.array([(a, b) for a in (0.0, 4.0, 8.0) for b in (0.0, 4.0, 8.0)])
    means = np.stack([X[y == j].mean(axis=0) for j in range(9)])
    assert np.abs(means - grid).max() < 0.3


def test_run_many_monotone_and_kmeanspp_no_worse(rng):
    X, _ = ex.blob_grid(rng=rng)
    runs = {name: ex.run_many(X, ex.K, name, n_runs=20, seed=0) for name in ex.INITS}
    for rs in runs.values():
        assert len(rs) == 20
        for r in rs:
            assert np.all(np.diff(r.history) <= 1e-9 * r.history[:-1])
    best = ex._best(runs)
    assert ex._summary(runs["k-means++"], best)["found"] >= ex._summary(runs["random"], best)["found"]


def test_plot_writes_png(tmp_path, rng):
    pytest.importorskip("matplotlib")
    X, _ = ex.blob_grid(n_per=15, rng=rng)
    runs = {name: ex.run_many(X, ex.K, name, n_runs=3) for name in ex.INITS}
    path = tmp_path / "fig.png"
    ex.plot(X, runs, path)
    assert path.stat().st_size > 0
