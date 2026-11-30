"""Delay (echo) with tempo sync and ping-pong.

TODO(YOU): feedback delay (ch. 13).  Echoes repeat and get darker: a ring-buffer delay line read with fractional
interpolation, a one-pole low-pass in the feedback loop (lp_hz), and a feedback gain.  Keep the loop bounded at
feedback > 1 (a saturator in the loop).  sync="on" replaces time_ms by one `division` note at `bpm`
(_sync.division_ms).  Ping-pong (stereo output) alternates echoes left/right.  mix is the wet/dry balance.
The heavy lifting is dsp/delayline.py feedback_delay_kernel (also yours); this pedal turns the parameters into
per-sample arrays, allocates the buffer, and mixes.
Starting point: coursework/karplus_strong.py ks_filter (delay line + feedback + low-pass).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import feedback_delay_kernel, pow2_at_least  # noqa: F401
from ._sync import DIVISIONS, division_ms  # noqa: F401

MAX_MS = 2000.0


@register
class Delay(Pedal):
    def __init__(self, name=None, stereo=True, **params):
        self.stereo = bool(stereo)
        self.stereo_out = self.stereo
        super().__init__(name, **params)

    def config(self):
        return {"stereo": self.stereo}

    def _setup(self):
        self.add("time_ms", 350.0, min=2.0, max=MAX_MS, unit="ms", smoothing_ms=100.0, test_range=(250.0, 350.0))
        self.add("feedback", 0.4, min=0.0, max=1.05)
        self.add("lp_hz", 5000.0, min=300.0, max=18000.0, unit="Hz", log=True)
        self.add("mix", 0.35, min=0.0, max=1.0)
        self.add("pingpong", "off", choices=["off", "on"])
        self.add("sync", "off", choices=["off", "on"])
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm", smoothing_ms=100.0)
        self.add("division", "1/8d", choices=DIVISIONS)

    def _prepare(self):
        # TODO(YOU): allocate the ring buffer (pow2_at_least(MAX_MS * sr / 1000) samples per channel), write position
        raise NotImplementedError("TODO(YOU): Delay._prepare")

    def _reset(self):
        # TODO(YOU): zero the buffer, the write position and the low-pass state
        raise NotImplementedError("TODO(YOU): Delay._reset")

    def _process(self, x, n):
        # TODO(YOU): per-sample arrays from the params -> feedback_delay_kernel -> wet/dry mix -> self._out[:, :n]
        raise NotImplementedError("TODO(YOU): Delay._process")
