"""Parametric EQ: low shelf + 3 peaking bands + high shelf.

DSP: a cascade of five RBJ-cookbook biquads (shelves with Q=0.707, peaks with
adjustable Q).  Frequencies, gains and Qs are smoothed parameters; the
coefficients are recomputed per sample (vectorised) while a parameter is
moving, and once per block when everything has settled.  See dsp/biquad.py.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.biquad import BiquadChain

KINDS = ["lowshelf", "peaking", "peaking", "peaking", "highshelf"]
DEFAULTS = {"ls": 100.0, "b1": 300.0, "b2": 1000.0, "b3": 3500.0, "hs": 8000.0}
BANDS = list(DEFAULTS)


@register
class EQ(Pedal):
    def _setup(self):
        for b in BANDS:
            lo, hi = (20.0, 2000.0) if b == "ls" else (1000.0, 18000.0) if b == "hs" else (50.0, 12000.0)
            self.add(f"{b}_freq", DEFAULTS[b], min=lo, max=hi, unit="Hz", log=True, smoothing_ms=30.0)
            self.add(f"{b}_gain", 0.0, min=-18.0, max=18.0, unit="dB", smoothing_ms=30.0)
            if b not in ("ls", "hs"):
                self.add(f"{b}_q", 1.0, min=0.2, max=10.0, smoothing_ms=30.0)

    def _prepare(self):
        self.chain = BiquadChain(KINDS, self.sr, self.nch)

    def _reset(self):
        self.chain.reset()

    def _args(self, n, collapse=True):
        P = self.params
        f = [P[f"{b}_freq"].tick(n, collapse).copy() for b in BANDS]
        g = [P[f"{b}_gain"].tick(n, collapse).copy() for b in BANDS]
        q = [P[f"{b}_q"].tick(n, collapse).copy() if f"{b}_q" in P else 0.7071 for b in BANDS]
        return f, q, g

    def _process(self, x, n):
        f, q, g = self._args(n)
        out = self._out[:, :n]
        self.chain.run(x, out, f, q, g)
        return out

    def response(self, freqs):
        """Magnitude response in dB at the current (static) settings."""
        P = self.params
        f = [P[f"{b}_freq"].value for b in BANDS]
        g = [P[f"{b}_gain"].value for b in BANDS]
        q = [P[f"{b}_q"].value if f"{b}_q" in P else 0.7071 for b in BANDS]
        return self.chain.response(freqs, f, q, g)
