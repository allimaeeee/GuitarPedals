"""Tremolo.

Amplitude modulation with an LFO (ch. 6).  g = 1 - depth * (1 - m) / 2 with the bipolar LFO m in
[-1, 1], so the gain swings between 1 and 1 - depth.  Shapes: sine, triangle, square (soft edges).  The rate is
in Hz or tempo-synced (sync="on": one cycle per `division` at `bpm`; rate_from_params in _lfo.py does that).
For stereo input, `spread` offsets the right channel's LFO by up to half a cycle (auto-pan).
Needs pedals/_lfo.py (also yours): the LFO phase must persist between blocks.
Starting point: coursework/lfo_tremolo.py (tremolo_gain, osc with a global sample index).
"""
import numpy as np

from ..core import Pedal, register
from ._lfo import LFO, rate_from_params, wave  # noqa: F401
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
        self.lfo = LFO()                       # the phase persists between blocks

    def _reset(self):
        self.lfo.reset()

    def _process(self, x, n):
        P = self.params
        ph = self.lfo.advance(rate_from_params(P, n), self.sr)        # phase in cycles, one per sample
        depth = P["depth"].tick(n)
        shape = P["shape"].value
        out = self._out[:, :n]
        for c in range(self.nch):
            # auto-pan: channel 1 is offset by up to half a cycle
            off = 0.5 * P["spread"].value if c == 1 else 0.0
            m = wave(ph + off, shape)                                 # bipolar LFO in [-1, 1]
            out[c] = x[c] * (1.0 - depth * (1.0 - m) / 2.0)           # gain swings between 1 and 1 - depth
        return out
