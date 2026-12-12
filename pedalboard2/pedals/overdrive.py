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
    # drive/tone/level are 0..1 or dB; asymmetry skews the clipper so it makes even harmonics (warmer).
    def _setup(self):
        self.add("drive", 0.4, min=0.0, max=1.0)
        self.add("tone", 0.5, min=0.0, max=1.0)
        self.add("level_db", 0.0, min=-30.0, max=18.0, unit="dB")
        self.add("asymmetry", 0.5, min=0.0, max=1.0)

    # pre-EQ: high-pass + peak, both applied before clipping.
    def _prepare_drive(self):
        self.pre = BiquadChain(["highpass", "peaking"], self.sr, self.nch)

    def _reset_drive(self):
        self.pre.reset()

    # Stage 1: pre-EQ (cut lows, boost mids) so the clipper reacts to the mids.
    def _process(self, x, n):
        P = self.params
        y = self._out[:, :n]
        self.pre.run(x, y, [200.0, 800.0], [0.6, 0.8], [0.0, 4.0])
        # Stage 2: drive 0..1 maps to 0..36 dB of gain.
        y *= np.power(10.0, P["drive"].tick(n) * 36.0 / 20.0)
        # Stage 3: asymmetric tanh clipper at 2x oversampling (up, shape, down).
        a = 1.0 + 0.6 * P["asymmetry"].value
        y[:] = self.os.down(asym_tanh(self.os.up(y), a))
        # Stage 4: tone sets a low-pass cutoff from 700 Hz to ~11 kHz (exponential, so the knob feels even).
        fc = 700.0 * np.power(10.0, P["tone"].tick(n, True) * 1.2)
        return self._finish(y, fc, P["level_db"].tick(n))
