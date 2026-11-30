"""LFO helper shared by the modulation pedals (phase = persistent accumulator)."""
import numpy as np

from ._sync import division_hz


class LFO:
    def __init__(self):
        self.phase = 0.0

    def reset(self):
        self.phase = 0.0

    def advance(self, rate_hz, sr):
        """Phases (cycles) for the next len(rate_hz) samples; rate may be an array."""
        ph = self.phase + np.cumsum(rate_hz / sr)
        self.phase = float(ph[-1] % 1.0)
        return ph


def rate_from_params(P, n):
    """Rate in Hz from `rate` or tempo-synced `bpm`/`division` params."""
    if "sync" in P and P["sync"].value == "on":
        return division_hz(P["bpm"].tick(n), P["division"].value)
    return P["rate"].tick(n)


def wave(ph, shape):
    """Bipolar LFO value in [-1, 1] from phase in cycles."""
    s = np.sin(2 * np.pi * ph)
    if shape == "triangle":
        return (2.0 / np.pi) * np.arcsin(s)
    if shape == "square":
        return np.tanh(8.0 * s) / np.tanh(8.0)   # soft edges: no clicks
    return s
