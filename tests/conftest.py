import numpy as np
import pytest

SEED = 0


@pytest.fixture
def rng():
    """A fresh generator with a fixed seed, so every test is reproducible."""
    return np.random.default_rng(SEED)
