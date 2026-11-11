"""Requirement 8: output must not depend on block size.
Add each effect here as you finish it."""
import numpy as np
import pytest
from pedalboard import Waveshaper, Biquad, NoiseGate, Cabinet, Series
from pedalboard.runner import render_array

SR = 48000
rng = np.random.default_rng(0)
X = 0.3 * np.sin(2 * np.pi * 220 * np.arange(SR) / SR) + 0.01 * rng.standard_normal(SR)


def builders():
    yield "waveshaper", lambda: Waveshaper("soft", gain=5.0, oversample=4)  # needs soft_clip
    yield "biquad", lambda: Biquad("lowpass", 2000, 0.7, 0.0)               # needs rbj_coeffs
    yield "gate", lambda: NoiseGate()                                       # needs _process
    yield "cab", lambda: Cabinet(rng.standard_normal(512) * 0.01)           # needs _process


@pytest.mark.parametrize("name,make", list(builders()))
def test_block_size_invariance(name, make):
    try:
        ref = render_array(make(), X, block=len(X))
    except NotImplementedError:
        pytest.skip("TODO(YOU) not implemented yet")
    for B in (32, 64, 128, 256, 500):
        out = render_array(make(), X, block=B)
        assert np.max(np.abs(out - ref)) < 1e-6, (name, B)
