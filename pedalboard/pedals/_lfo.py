"""LFO helper shared by the modulation pedals (tremolo, chorus, phaser, univibe, wah).

TODO(YOU): the LFO phase accumulator and the wave shapes.  The phase must persist across blocks so the
oscillation is continuous at block boundaries (block-size invariance depends on it).
Starting point: coursework/lfo_tremolo.py (osc with a global sample index; osc_variable_rate; tremolo_gain).
"""
import numpy as np

from ._sync import division_hz


class LFO:
    def __init__(self):
        self.phase = 0.0

    def reset(self):
        self.phase = 0.0

    def advance(self, rate_hz, sr):
        """TODO(YOU): return the phases (in cycles, not wrapped within the block) for the next len(rate_hz)
        samples, where rate_hz is an array (one rate per sample, so the rate can change smoothly), and store the
        wrapped phase of the last sample in self.phase for the next block.  Hint: phase + np.cumsum(rate_hz / sr)."""
        raise NotImplementedError("TODO(YOU): LFO.advance")


def rate_from_params(P, n):
    """Rate in Hz from `rate` or tempo-synced `bpm`/`division` params (provided)."""
    if "sync" in P and P["sync"].value == "on":
        return division_hz(P["bpm"].tick(n), P["division"].value)
    return P["rate"].tick(n)


def wave(ph, shape):
    """TODO(YOU): bipolar LFO value in [-1, 1] from the phase in cycles, for shape in
    'sine' (default), 'triangle' and 'square'.  Make the square's edges soft (e.g. tanh(8*sin)) so it does not click."""
    raise NotImplementedError("TODO(YOU): wave")
