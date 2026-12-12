"""LFO helper shared by the modulation pedals (phase = persistent accumulator)."""
import numpy as np

from ._sync import division_hz


# Low-frequency oscillator. Only the phase (in cycles, 0..1) is stored; the waveform is computed from it.
# DIFFERS from pedalboard/: same code; pedalboard/ documents it against the coursework (coursework/lfo_tremolo.py).
class LFO:
    def __init__(self):
        self.phase = 0.0

    def reset(self):
        self.phase = 0.0

    # Accumulate rate/sr per sample. Keeping the phase between blocks makes the LFO continuous across block boundaries.
    def advance(self, rate_hz, sr):
        """Phases (cycles) for the next len(rate_hz) samples; rate may be an array."""
        ph = self.phase + np.cumsum(rate_hz / sr)
        self.phase = float(ph[-1] % 1.0)
        return ph


# Use the free-running rate, or derive it from tempo + note division when sync is on.
def rate_from_params(P, n):
    """Rate in Hz from `rate` or tempo-synced `bpm`/`division` params."""
    if "sync" in P and P["sync"].value == "on":
        return division_hz(P["bpm"].tick(n), P["division"].value)
    return P["rate"].tick(n)


# Map phase to a waveform in [-1, 1]: sine, triangle (via arcsin of a sine) or a soft-edged square.
def wave(ph, shape):
    """Bipolar LFO value in [-1, 1] from phase in cycles."""
    s = np.sin(2 * np.pi * ph)
    if shape == "triangle":
        return (2.0 / np.pi) * np.arcsin(s)
    if shape == "square":
        return np.tanh(8.0 * s) / np.tanh(8.0)   # soft edges: no clicks
    return s
