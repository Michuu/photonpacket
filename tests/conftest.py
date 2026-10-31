import numpy as np
import pytest


def make_series(rng, nframes=40, maxn=5, shape=(7, 9), dtype=np.uint16):
    """random flat frameseries layout: photons (N,2), idxs"""
    n = rng.integers(0, maxn + 1, nframes)
    idxs = np.r_[0, np.cumsum(n)]
    ph = np.stack([rng.integers(0, s, idxs[-1]) for s in shape], 1).astype(dtype)
    return ph, idxs


@pytest.fixture
def rng():
    return np.random.default_rng(1234)
