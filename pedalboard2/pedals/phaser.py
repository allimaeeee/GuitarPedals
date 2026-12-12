"""Phaser.

DSP: a cascade of 2-8 first-order **all-pass** filters (dsp/modulation.py)
whose break frequency is swept by an LFO, ``f = fmin * (fmax/fmin)**pos`` with
``pos = 0.5 + 0.5 * depth * lfo``.  Each stage rotates the phase by up to 180
degrees; summing the cascade with the dry signal cancels frequencies where the
total phase shift is 180 degrees, giving N/2 moving notches.  ``feedback``
routes the last stage back to the input to deepen/sharpen the notches
(|feedback| < 1 keeps it stable since every stage has unit gain).  The LFO phase
is a persistent accumulator; rate is free-running or tempo-synced.
Reference: Smith, *Physical Audio Signal Processing*, "Phasing" (CCRMA).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.modulation import allpass_cascade_kernel, allpass_coeff
from ._lfo import LFO, rate_from_params, wave
from ._sync import DIVISIONS


@register
# DIFFERS from pedalboard/: identical code; pedalboard/ has more comments and a docstring that points to the coursework.
class Phaser(Pedal):
    # freq_min/freq_max = sweep range of the all-pass break frequency; stages = number of all-pass sections (2 per notch).
    def _setup(self):
        self.add("rate", 0.5, min=0.02, max=10.0, unit="Hz")
        self.add("depth", 0.8, min=0.0, max=1.0)
        self.add("freq_min", 300.0, min=50.0, max=2000.0, unit="Hz", log=True)
        self.add("freq_max", 3500.0, min=500.0, max=10000.0, unit="Hz", log=True)
        self.add("feedback", 0.4, min=-0.95, max=0.95)
        self.add("stages", "4", choices=["2", "4", "6", "8"])
        self.add("wave", "sine", choices=["sine", "triangle"])
        self.add("mix", 0.5, min=0.0, max=1.0)
        self.add("sync", "off", choices=["off", "on"])
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm")
        self.add("division", "1/2", choices=DIVISIONS)

    # _A holds the all-pass coefficient for every stage and sample (all stages share one value here).
    def _prepare(self):
        self.lfo = LFO()
        self._A = np.zeros((8, self.max_block))

    # z = per-stage filter state, last = the previous output (needed for feedback).
    def _reset(self):
        self.lfo.reset()
        self.z = np.zeros((self.nch, 8))
        self.last = np.zeros(self.nch)

    # LFO -> sweep position 0..1 (depth narrows the sweep around the middle).
    def _process(self, x, n):
        P = self.params
        ph = self.lfo.advance(rate_from_params(P, n), self.sr)
        pos = 0.5 + 0.5 * P["depth"].tick(n) * wave(ph, P["wave"].value)
        # Sweep exponentially between fmin and fmax (equal musical distance per step); keep fmax a bit above fmin.
        fmin = P["freq_min"].tick(n)
        fmax = np.maximum(P["freq_max"].tick(n), fmin * 1.01)
        # Break frequency -> coefficient, one per sample.
        a = allpass_coeff(fmin * np.power(fmax / fmin, pos), self.sr)
        A = self._A[:, :n]
        # Same coefficient for every stage.
        A[:] = a
        out = self._out[:, :n]
        # Run the all-pass cascade with feedback.
        allpass_cascade_kernel(x, A, int(P["stages"].value), P["feedback"].tick(n, True), self.z, self.last, out)
        # Blend dry and shifted signal; the notches appear where the two cancel.
        mix = P["mix"].tick(n)
        out *= mix
        out += x * (1.0 - mix)
        return out
