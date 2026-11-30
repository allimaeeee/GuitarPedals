"""Shared plumbing for the oversampled drive pedals."""
import numpy as np

from ..core import Pedal
from ..dsp.biquad import BiquadChain
from ..dsp.oversample import Oversampler2x


class DrivePedal(Pedal):
    """Base: allocates an oversampler + a DC blocker + a tone filter."""

    def _prepare(self):
        C = self.nch
        self.os = Oversampler2x(C)
        self.dc = BiquadChain(["highpass"], self.sr, C)
        self.tone_f = BiquadChain(["lowpass"], self.sr, C)
        self._prepare_drive()

    def _prepare_drive(self):
        pass

    def _reset(self):
        self.os.reset()
        self.dc.reset()
        self.tone_f.reset()
        self._reset_drive()

    def _reset_drive(self):
        pass

    def _finish(self, y, tone_fc, level_db_arr):
        self.dc.run(y, y, 20.0, 0.7071)
        self.tone_f.run(y, y, tone_fc, 0.7071)
        y *= np.power(10.0, level_db_arr * 0.05)
        return y
