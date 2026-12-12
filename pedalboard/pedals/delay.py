"""Delay (echo) with tempo sync and ping-pong.

Feedback delay (ch. 13).  Echoes repeat and get darker: a ring-buffer delay line read with fractional
interpolation, a one-pole low-pass in the feedback loop (lp_hz), and a feedback gain.  The loop is kept bounded at
feedback > 1 (a saturator in the loop).  sync="on" replaces time_ms by one `division` note at `bpm`
(_sync.division_ms).  Ping-pong (stereo output) alternates echoes left/right.  mix is the wet/dry balance.
The heavy lifting is dsp/delayline.py feedback_delay_kernel; this pedal turns the parameters into
per-sample arrays, allocates the buffer, and mixes.
Starting point: coursework/karplus_strong.py ks_filter (delay line + feedback + low-pass).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import feedback_delay_kernel, pow2_at_least  # noqa: F401
from ._sync import DIVISIONS, division_ms  # noqa: F401

MAX_MS = 2000.0


@register
# DIFFERS from pedalboard2/: identical code; pedalboard2 has a different (shorter) docstring and fewer comments.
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
        L = pow2_at_least(int(MAX_MS * 1e-3 * self.sr) + 8)      # ring buffer long enough for the longest delay
        self.buf = np.zeros((self.nch, L))
        self._wet = np.zeros((self.nch, self.max_block))

    def _reset(self):
        self.buf[:] = 0.0
        self.wpos = 0
        self.lps = np.zeros(self.nch)                            # the loop low-pass's memory

    def _process(self, x, n):
        P = self.params
        if P["sync"].value == "on":
            ms = np.minimum(division_ms(P["bpm"].tick(n), P["division"].value), MAX_MS)
        else:
            ms = P["time_ms"].tick(n)
        d = np.maximum(ms * self.sr / 1000.0, 1.0)               # delay in samples, one per sample
        lpa = np.exp(-2.0 * np.pi * P["lp_hz"].tick(n, True) / self.sr)   # one-pole low-pass coefficient
        wet = self._wet[:, :n]
        self.wpos = feedback_delay_kernel(x, self.buf, self.wpos, d, P["feedback"].tick(n, True), lpa,
                                          self.lps, P["pingpong"].value == "on" and self.nch == 2, wet)
        out = self._out[:, :n]
        np.multiply(wet, P["mix"].tick(n), out=out)               # dry always passes; mix scales the echoes
        out += x
        return out
