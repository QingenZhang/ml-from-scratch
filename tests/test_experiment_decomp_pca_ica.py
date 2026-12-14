import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "decomp_pca_ica.py"
_spec = importlib.util.spec_from_file_location("decomp_pca_ica", _path)
ex = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ex
_spec.loader.exec_module(ex)


@pytest.mark.parametrize("kind", ex.KINDS)
def test_iid_sources(rng, kind):
    S = ex.iid_sources(kind, 20000, 3, rng)
    assert S.shape == (20000, 3)
    np.testing.assert_allclose(S.mean(axis=0), 0, atol=0.05)
    np.testing.assert_allclose(S.std(axis=0), 1, atol=0.05)


def test_iid_sources_unknown_kind(rng):
    with pytest.raises(ValueError):
        ex.iid_sources("cauchy", 10, 2, rng)


def test_mixing_matrix_conditioned(rng):
    assert np.linalg.cond(ex.mixing_matrix(4, rng, cond_max=8.0)) <= 8.0


def test_voices_heavy_tailed(rng):
    S, t = ex.voices(rng=rng)
    assert S.shape == (4000, 3) and t.shape == (4000,)
    np.testing.assert_allclose(S.std(axis=0), 1.0)
    excess_kurtosis = np.mean(S ** 4, axis=0) - 3.0
    assert np.all(excess_kurtosis > 0)


def test_match_recovers_permutation_and_sign(rng):
    S = rng.normal(size=(500, 3))
    S_hat = S[:, [2, 0, 1]] * np.array([-2.0, 1.0, 0.5])
    perm, signed, absC = ex.match(S, S_hat)
    np.testing.assert_array_equal(perm, [1, 2, 0])
    np.testing.assert_allclose(signed, [1.0, 1.0, -1.0])
    assert absC.shape == (3, 3)


def test_separation_curves_laplace_beats_gaussian():
    curves = ex.separation_curves(n=2000, epochs=40)
    assert set(curves) == set(ex.KINDS)
    assert all(c.shape == (41,) for c in curves.values())
    assert curves["laplace"][-1] < 0.1 < curves["gaussian"][-1]


def test_plot_writes_png(tmp_path):
    pytest.importorskip("matplotlib")
    path = tmp_path / "fig.png"
    ex.plot(path, epochs=3)
    assert path.stat().st_size > 0
