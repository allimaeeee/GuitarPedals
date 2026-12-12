"""Shared plumbing for the oversampled drive pedals."""
import numpy as np

from ..core import Pedal
from ..dsp.biquad import BiquadChain
from ..dsp.oversample import Oversampler2x


# Shared by overdrive/fuzz/distortion: the oversampler, DC blocker and tone filter are the same everywhere.
class DrivePedal(Pedal):
    """Base: allocates an oversampler + a DC blocker + a tone filter."""

    def _prepare(self):
        C = self.nch
        # Oversampler: clipping creates harmonics above Nyquist that would alias, so clip at 2x the sample rate.
        self.os = Oversampler2x(C)
        # DC blocker: asymmetric clipping adds a DC offset that must be removed.
        self.dc = BiquadChain(["highpass"], self.sr, C)
        # Tone control: a low-pass that darkens the harsh clipped signal.
        self.tone_f = BiquadChain(["lowpass"], self.sr, C)
        self._prepare_drive()

    # Hook for subclass-specific filters.
    def _prepare_drive(self):
        pass

    def _reset(self):
        self.os.reset()
        self.dc.reset()
        self.tone_f.reset()
        self._reset_drive()

    def _reset_drive(self):
        pass

    # Common output stage: remove DC, apply the tone low-pass, then the output level (dB -> linear).
    def _finish(self, y, tone_fc, level_db_arr):
        self.dc.run(y, y, 20.0, 0.7071)
        self.tone_f.run(y, y, tone_fc, 0.7071)
        y *= np.power(10.0, level_db_arr * 0.05)
        return y
