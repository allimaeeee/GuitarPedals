"""LFO helper shared by the modulation pedals (tremolo, chorus, phaser, univibe, wah).

The LFO phase accumulator and the wave shapes.  The phase persists across blocks so the oscillation is
continuous at block boundaries (block-size invariance depends on it).
Like osc_variable_rate in coursework/lfo_tremolo.py, but the phase is in cycles and vectorised with np.cumsum.
"""
import numpy as np

from ._sync import division_hz


# DIFFERS from pedalboard2/: same code; pedalboard2 has a shorter docstring (no coursework references).
class LFO:
    def __init__(self):
        self.phase = 0.0

    def reset(self):
        self.phase = 0.0

    def advance(self, rate_hz, sr):
        """Phases (in cycles, not wrapped within the block) for the next len(rate_hz) samples.  rate_hz is an
        array with one rate per sample, so the rate can change smoothly."""
        ph = self.phase + np.cumsum(rate_hz / sr)      # integrate the frequency: theta += f * dt
        self.phase = float(ph[-1] % 1.0)               # remember the wrapped phase for the next block
        return ph


def rate_from_params(P, n):
    """Rate in Hz from `rate` or tempo-synced `bpm`/`division` params (provided)."""
    if "sync" in P and P["sync"].value == "on":
        return division_hz(P["bpm"].tick(n), P["division"].value)
    return P["rate"].tick(n)


def wave(ph, shape):
    """Bipolar LFO value in [-1, 1] from the phase in cycles, for shape 'sine' (default), 'triangle', 'square'."""
    s = np.sin(2.0 * np.pi * ph)
    if shape == "triangle":
        return (2.0 / np.pi) * np.arcsin(s)            # arcsin of a sine is a triangle wave
    if shape == "square":
        return np.tanh(8.0 * s) / np.tanh(8.0)         # soft edges, so it does not click
    return s
