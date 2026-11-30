"""Gain / Boost / Volume.

DSP: multiply by a linear gain derived from a dB parameter.  The dB value is
smoothed (one-pole) and converted per sample, so automation never steps.
Used as a clean boost before drive pedals or as a volume/master control.
"""
import numpy as np

from ..core import Pedal, register


@register
class Gain(Pedal):
    def _setup(self):
        self.add("gain_db", 0.0, min=-60.0, max=36.0, unit="dB", smoothing_ms=20.0)

    def _process(self, x, n):
        g = self.params["gain_db"].tick(n)
        lin = np.power(10.0, g * 0.05)
        out = self._out[:, :n]
        np.multiply(x, lin, out=out)
        return out
