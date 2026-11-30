"""Tremolo.

TODO(YOU): amplitude modulation with an LFO (ch. 6).  g = 1 - depth * (1 - m) / 2 with the bipolar LFO m in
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
        # TODO(YOU): self.lfo = LFO()
        raise NotImplementedError("TODO(YOU): Tremolo._prepare")

    def _reset(self):
        # TODO(YOU): self.lfo.reset()
        raise NotImplementedError("TODO(YOU): Tremolo._reset")

    def _process(self, x, n):
        # TODO(YOU): ph = self.lfo.advance(rate_from_params(self.params, n), self.sr); gain from wave(ph, shape);
        # return x * gain written into self._out[:, :n]
        raise NotImplementedError("TODO(YOU): Tremolo._process")
