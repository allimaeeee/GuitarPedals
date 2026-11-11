"""Noise gate. [YOU] the RMS/envelope logic (ch. 13)."""
import numpy as np
from .effect import Effect


class NoiseGate(Effect):
    def __init__(self, threshold_db=-50.0, attack_ms=2.0, release_ms=80.0, sr=48000):
        super().__init__(sr)
        self.threshold_db = threshold_db
        self.env = 0.0   # envelope follower state, persists across blocks
        self.gain = 0.0  # gate gain state, persists across blocks
        # TODO(YOU): attack/release one-pole coefficients from the ms values

    def _process(self, x):
        # TODO(YOU):
        #  1. envelope follower on |x| or running RMS (state in self.env)
        #  2. compare to threshold -> target gain 0 or 1
        #  3. smooth the gain with attack/release (state in self.gain)
        #  4. return x * gain
        # Per-sample python loop is fine first; vectorize or numba later
        # once the profiler says it matters.
        raise NotImplementedError
