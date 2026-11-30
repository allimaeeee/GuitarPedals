"""Phaser.

TODO(YOU): the all-pass stages (ch. 12/13).  A cascade of 2-8 first-order all-pass filters whose break frequency is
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
        # TODO(YOU): self.lfo = LFO(); a coefficient array (8, max_block)
        raise NotImplementedError("TODO(YOU): Phaser._prepare")

    def _reset(self):
        # TODO(YOU): zero the stage states z (nch, 8), the feedback memory, and the LFO phase
        raise NotImplementedError("TODO(YOU): Phaser._reset")

    def _process(self, x, n):
        # TODO(YOU): per-sample coefficients from the LFO -> allpass_cascade_kernel -> mix with the dry signal -> self._out[:, :n]
        raise NotImplementedError("TODO(YOU): Phaser._process")
