import importlib.util
import struct
import sys
from pathlib import Path

import numpy as np
import pytest

_path = Path(__file__).resolve().parents[1] / "experiments" / "nn_mnist.py"
_spec = importlib.util.spec_from_file_location("nn_mnist", _path)
ex = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = ex
_spec.loader.exec_module(ex)


def _idx_bytes(a: np.ndarray, type_code: int = 0x08) -> bytes:
    return bytes([0, 0, type_code, a.ndim]) + struct.pack(f">{a.ndim}I", *a.shape) + a.tobytes()


def test_parse_idx_round_trip(rng):
    a = rng.integers(0, 256, size=(3, 4, 5)).astype(np.uint8)
    np.testing.assert_array_equal(ex.parse_idx(_idx_bytes(a)), a)
    labels = np.arange(7, dtype=np.uint8)
    np.testing.assert_array_equal(ex.parse_idx(_idx_bytes(labels)), labels)


def test_parse_idx_rejects_bad_files(rng):
    a = rng.integers(0, 256, size=(2, 3)).astype(np.uint8)
    good = _idx_bytes(a)
    with pytest.raises(ValueError):
        ex.parse_idx(b"\x01" + good[1:])
    with pytest.raises(ValueError):
        ex.parse_idx(_idx_bytes(a, type_code=0x0D))
    with pytest.raises(ValueError):
        ex.parse_idx(good[:-1])


@pytest.fixture
def tiny(rng):
    def make(n):
        X = rng.normal(size=(n, 6))
        y = np.argmax(X[:, :3], axis=1)
        return X, y

    X, y = make(90)
    Xt, yt = make(30)
    return X, y, Xt, yt


def test_runs_shapes(tiny):
    mom = ex.momentum_runs(*tiny, epochs=2, hidden=4)
    assert set(mom) == set(ex.MOMENTA)
    for run in mom.values():
        assert run["loss_curve"].shape == (3,)
        assert 0 <= run["test_accuracy"] <= 1
    widths = ex.width_sweep(*tiny, widths=(2, 4), epochs=2)
    assert widths["widths"].tolist() == [2, 4]
    assert widths["test_accuracy"].shape == (2,)


def test_plot_writes_png(tiny, tmp_path):
    pytest.importorskip("matplotlib")
    mom = ex.momentum_runs(*tiny, epochs=2, hidden=4)
    widths = ex.width_sweep(*tiny, widths=(2, 4), epochs=2)
    out = tmp_path / "fig.png"
    ex.plot(mom, widths, out)
    assert out.stat().st_size > 0
