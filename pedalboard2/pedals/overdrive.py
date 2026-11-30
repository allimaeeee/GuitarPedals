"""Overdrive (low gain, Tube-Screamer-flavoured).

DSP chain: **pre-EQ** (high-pass at 200 Hz + a +4 dB peak at 800 Hz: the
"mid hump", so low notes don't flub the clipper) -> drive gain (0-36 dB)
-> **2x oversampled asymmetric tanh** waveshaper (positive half saturates at
+1, negative half later, giving even harmonics) -> DC blocker -> **tone**
low-pass (0.7 kHz .. 11 kHz) -> level.
Inspired by the Ibanez Tube Screamer's clipping-stage voicing (behavior only).
"""
import numpy as np

from ..core import register
from ..dsp.biquad import BiquadChain
from ..dsp.shapers import asym_tanh
from ._drive import DrivePedal


@register
class Overdrive(DrivePedal):
    def _setup(self):
        self.add("drive", 0.4, min=0.0, max=1.0)
        self.add("tone", 0.5, min=0.0, max=1.0)
        self.add("level_db", 0.0, min=-30.0, max=18.0, unit="dB")
        self.add("asymmetry", 0.5, min=0.0, max=1.0)

    def _prepare_drive(self):
        self.pre = BiquadChain(["highpass", "peaking"], self.sr, self.nch)

    def _reset_drive(self):
        self.pre.reset()

    def _process(self, x, n):
        P = self.params
        y = self._out[:, :n]
        self.pre.run(x, y, [200.0, 800.0], [0.6, 0.8], [0.0, 4.0])
        y *= np.power(10.0, P["drive"].tick(n) * 36.0 / 20.0)
        a = 1.0 + 0.6 * P["asymmetry"].value
        y[:] = self.os.down(asym_tanh(self.os.up(y), a))
        fc = 700.0 * np.power(10.0, P["tone"].tick(n, True) * 1.2)
        return self._finish(y, fc, P["level_db"].tick(n))
