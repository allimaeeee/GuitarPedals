"""Tremolo.

DSP: amplitude modulation, ``g = 1 - depth * (1 - m) / 2`` with the bipolar LFO
``m`` in [-1, 1] (so g swings between 1 and 1 - depth).  Shapes: **sine**,
**triangle** and **square** (a tanh-softened square, so the edges ramp over a
few ms instead of clicking).  The rate is in Hz or **tempo-synced**
(``sync="on"``: one cycle per ``division`` at ``bpm``).  For stereo input,
``spread`` offsets the right channel's LFO by up to half a cycle (auto-pan
style).  The phase is a persistent accumulator, so blocks join seamlessly.
"""
import numpy as np

from ..core import Pedal, register
from ._lfo import LFO, rate_from_params, wave
from ._sync import DIVISIONS


@register
class Tremolo(Pedal):
    def _setup(self):
        self.add("rate", 5.0, min=0.05, max=25.0, unit="Hz")
        self.add("depth", 0.6, min=0.0, max=1.0)
        self.add("shape", "sine", choices=["sine", "triangle", "square"])
        self.add("spread", 0.0, min=0.0, max=1.0)
        self.add("sync", "off", choices=["off", "on"])
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm")
        self.add("division", "1/8", choices=DIVISIONS)

    def _prepare(self):
        self.lfo = LFO()

    def _reset(self):
        self.lfo.reset()

    def _process(self, x, n):
        P = self.params
        ph = self.lfo.advance(rate_from_params(P, n), self.sr)
        depth = P["depth"].tick(n)
        shape = P["shape"].value
        out = self._out[:, :n]
        off = P["spread"].tick(n) * 0.5
        for c in range(self.nch):
            m = wave(ph + (off if c % 2 else 0.0), shape)
            out[c] = x[c] * (1.0 - depth * (1.0 - m) * 0.5)
        return out
