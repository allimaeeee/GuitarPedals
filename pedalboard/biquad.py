"""Biquad (RBJ cookbook). Used for parametric EQ, wah, filter pedal.

[YOU] everything in rbj_coeffs and the per-sample difference equation.
[AI]  only the block plumbing/state handoff via scipy.signal.lfilter.
"""
import numpy as np
from scipy import signal
from .effect import Effect


def rbj_coeffs(kind, f0, q, gain_db, sr):
    """Return (b, a) normalized so a[0] == 1.

    TODO(YOU): implement from the Audio EQ Cookbook for kinds:
      'lowpass', 'highpass', 'bandpass', 'peaking', 'lowshelf', 'highshelf'
    """
    raise NotImplementedError


class Biquad(Effect):
    def __init__(self, kind="peaking", f0=1000.0, q=0.7, gain_db=0.0, sr=48000):
        super().__init__(sr)
        self.kind, self.f0, self.q, self.gain_db = kind, f0, q, gain_db
        self.b, self.a = rbj_coeffs(kind, f0, q, gain_db, sr)
        self.zi = np.zeros(2)  # filter memory persists across blocks

    def retune(self, f0=None, q=None, gain_db=None):
        # TODO(YOU): coefficient changes can click. Is it enough to recompute
        # per block, or do you need to smooth f0/q? Try it with a sine sweep.
        self.f0 = f0 or self.f0
        self.q = q or self.q
        self.gain_db = self.gain_db if gain_db is None else gain_db
        self.b, self.a = rbj_coeffs(self.kind, self.f0, self.q, self.gain_db, self.sr)

    def _process(self, x):
        y, self.zi = signal.lfilter(self.b, self.a, x, zi=self.zi)
        return y
