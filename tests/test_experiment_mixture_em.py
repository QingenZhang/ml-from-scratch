import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "mixture_em.py"
_spec = importlib.util.spec_from_file_location("mixture_em", _path)
ex = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ex
_spec.loader.exec_module(ex)


def test_sample_mixture_matches_truth(rng):
    X, z = ex.sample_mixture(20_000, **ex.TRUE, rng=rng)
    assert X.shape == (20_000, 2) and z.shape == (20_000,)
    assert set(np.unique(z)) == {0, 1, 2}
    for j in range(3):
        Xj = X[z == j]
        assert abs(len(Xj) / len(X) - ex.TRUE["weights"][j]) < 0.02
        np.testing.assert_allclose(Xj.mean(axis=0), ex.TRUE["means"][j], atol=0.1)
        np.testing.assert_allclose(np.cov(Xj.T), ex.TRUE["covariances"][j], atol=0.15)


def test_agreement_and_run_em(rng):
    z = rng.integers(0, 3, 300)
    assert ex.agreement((z + 1) % 3, z, 3) == 1.0
    assert ex.agreement(rng.integers(0, 3, 300), z, 3) < 0.5
    X, _ = ex.sample_mixture(300, **ex.TRUE, rng=rng)
    runs = ex.run_em(X, 3, n_runs=4)
    assert len(runs) == 4
    for r in runs:
        assert np.all(np.diff(r.history) >= -1e-9 * np.abs(r.history[:-1]))


def test_plot_writes_png(tmp_path, rng):
    pytest.importorskip("matplotlib")
    X, z = ex.sample_mixture(150, **ex.TRUE, rng=rng)
    runs = ex.run_em(X, 3, n_runs=2)
    labels = rng.integers(0, 3, len(X))
    path = tmp_path / "fig.png"
    ex.plot(X, z, runs, labels, path)
    assert path.stat().st_size > 0
