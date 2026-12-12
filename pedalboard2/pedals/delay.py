"""Delay (echo) with tempo sync and ping-pong.

DSP: a ring-buffer **fractional delay line** read with 4-point Hermite
interpolation (dsp/delayline.py); the wet signal is passed through a
**one-pole low-pass in the feedback loop** (each repeat gets darker, like
tape/analog delays) and a **soft saturator** ``2*tanh(fb*y/2)`` that makes the
loop unconditionally bounded even at feedback > 1 (self-oscillation).

``sync="on"`` replaces ``time_ms`` by one ``division`` note at ``bpm``.
**Ping-pong** (stereo output): the input enters line 0, and each line feeds the
other, so the echoes alternate left/right (period 2x delay time).
Mono-in -> stereo-out when ``stereo=True`` (constructor option).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import feedback_delay_kernel, pow2_at_least
from ._sync import DIVISIONS, division_ms

# Longest delay supported; sets the ring buffer size.
MAX_MS = 2000.0


@register
# DIFFERS from pedalboard/: identical code; pedalboard/ has more comments and a longer docstring that points to coursework/karplus_strong.py.
class Delay(Pedal):
    # stereo is a constructor option (not a param) because it changes the channel layout.
    def __init__(self, name=None, stereo=True, **params):
        self.stereo = bool(stereo)
        self.stereo_out = self.stereo
        super().__init__(name, **params)

    def config(self):
        return {"stereo": self.stereo}

    # time_ms is smoothed slowly (100 ms) so changing it gives a tape-like pitch glide instead of a click.
    def _setup(self):
        self.add("time_ms", 350.0, min=2.0, max=MAX_MS, unit="ms", smoothing_ms=100.0, test_range=(250.0, 350.0))
        self.add("feedback", 0.4, min=0.0, max=1.05)
        self.add("lp_hz", 5000.0, min=300.0, max=18000.0, unit="Hz", log=True)
        self.add("mix", 0.35, min=0.0, max=1.0)
        self.add("pingpong", "off", choices=["off", "on"])
        self.add("sync", "off", choices=["off", "on"])
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm", smoothing_ms=100.0)
        self.add("division", "1/8d", choices=DIVISIONS)

    # Ring buffer length: next power of two above the maximum delay.
    def _prepare(self):
        L = pow2_at_least(int(MAX_MS * 1e-3 * self.sr) + 8)
        self.buf = np.zeros((self.nch, L))
        self._wet = np.zeros((self.nch, self.max_block))

    # Clear the buffer, write position and feedback filter state.
    def _reset(self):
        self.buf[:] = 0.0
        self.wpos = 0
        self.lps = np.zeros(self.nch)

    # Delay time in ms comes from the time knob or from bpm + note division.
    def _process(self, x, n):
        P = self.params
        if P["sync"].value == "on":
            ms = np.minimum(division_ms(P["bpm"].tick(n), P["division"].value), MAX_MS)
        else:
            ms = P["time_ms"].tick(n)
        # Convert ms to samples; at least 1 so the read is always behind the write.
        d = np.maximum(ms * self.sr / 1000.0, 1.0)
        # One-pole low-pass coefficient from the damping frequency.
        lpa = np.exp(-2 * np.pi * P["lp_hz"].tick(n, True) / self.sr)
        # The kernel does the whole echo loop (read, damp, saturate, write back).
        wet = self._wet[:, :n]
        self.wpos = feedback_delay_kernel(x, self.buf, self.wpos, d, P["feedback"].tick(n, True), lpa,
                                          self.lps, P["pingpong"].value == "on" and self.nch == 2, wet)
        # Output = dry + wet * mix (the dry signal is always at full level).
        out = self._out[:, :n]
        np.multiply(wet, P["mix"].tick(n), out=out)
        out += x
        return out
