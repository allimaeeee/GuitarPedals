"""Phaser.

The all-pass stages (ch. 12/13).  A cascade of 2-8 first-order all-pass filters whose break frequency is
swept by an LFO between freq_min and freq_max (geometrically: f = fmin * (fmax/fmin)**pos, pos = 0.5 + 0.5 * depth *
lfo).  Summing the cascade with the dry signal cancels the frequencies where the total phase shift is 180 degrees,
giving N/2 moving notches.  `feedback` from the last stage back to the input deepens the notches (|feedback| < 1).
Needs dsp/modulation.py allpass_coeff and allpass_cascade_kernel and pedals/_lfo.py (all yours).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.modulation import allpass_cascade_kernel, allpass_coeff  # noqa: F401
from ._lfo import LFO, rate_from_params, wave  # noqa: F401
from ._sync import DIVISIONS


@register
# DIFFERS from pedalboard2/: identical code; pedalboard2 has a different docstring and fewer comments.
class Phaser(Pedal):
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

    def _prepare(self):
        self.lfo = LFO()
        self._A = np.zeros((8, self.max_block))                  # coefficient per stage per sample

    def _reset(self):
        self.lfo.reset()
        self.z = np.zeros((self.nch, 8))                         # the stages' states
        self.last = np.zeros(self.nch)                           # last cascade output, for the feedback

    def _process(self, x, n):
        P = self.params
        ph = self.lfo.advance(rate_from_params(P, n), self.sr)
        pos = 0.5 + 0.5 * P["depth"].tick(n) * wave(ph, P["wave"].value)   # sweep position in [0, 1]
        fmin = P["freq_min"].tick(n)
        fmax = np.maximum(P["freq_max"].tick(n), fmin * 1.01)
        a = allpass_coeff(fmin * np.power(fmax / fmin, pos), self.sr)      # geometric sweep fmin..fmax
        A = self._A[:, :n]
        A[:] = a                                                 # every stage uses the same break frequency
        out = self._out[:, :n]
        allpass_cascade_kernel(x, A, int(P["stages"].value), P["feedback"].tick(n, True), self.z, self.last, out)
        mix = P["mix"].tick(n)
        out *= mix                                               # (1 - mix) * dry + mix * cascade
        out += x * (1.0 - mix)
        return out
