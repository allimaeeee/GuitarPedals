"""Waveshaper with oversampling.

[YOU] transfer curves (ch. 13): hard clip, tanh, asymmetric.
[AI]  stateful oversampling wrapper (read Esqueda/Yeh, then explain it to me).
"""
import numpy as np
from scipy import signal
from .effect import Effect


def hard_clip(x):
    # TODO(YOU): clip to [-1, 1]
    raise NotImplementedError


def soft_clip(x):
    # TODO(YOU): tanh soft clipping
    raise NotImplementedError


def asym_clip(x):
    # TODO(YOU): asymmetric curve (different positive/negative knee), tube-like.
    # Note: asymmetry adds even harmonics and a DC offset -> see dc_block below.
    raise NotImplementedError


CURVES = {"hard": hard_clip, "soft": soft_clip, "asym": asym_clip}


class Waveshaper(Effect):
    def __init__(self, curve="soft", gain=4.0, level=0.5, oversample=4, sr=48000):
        super().__init__(sr, gain=gain, level=level)
        self.curve = CURVES[curve]
        self.L = oversample
        if self.L > 1:
            # [AI] anti-image / anti-alias lowpass at 0.9 * original Nyquist,
            # expressed at the oversampled rate. IIR (SOS) so it carries state.
            self.sos = signal.ellip(8, 0.1, 80, 0.9 / self.L, output="sos")
            self.zi_up = np.zeros((self.sos.shape[0], 2))
            self.zi_down = np.zeros((self.sos.shape[0], 2))
        # [AI] one-pole DC blocker state (asymmetric curves create DC)
        self._dc_x = 0.0
        self._dc_y = 0.0
        # TODO(YOU, optional): pre/post emphasis filters using Biquad

    def _shape(self, x):
        return self.curve(x)

    def _process(self, x):
        B = len(x)
        g = self.p("gain", B)
        lv = self.p("level", B)
        if self.L == 1:
            y = self._shape(x * g)
        else:
            L = self.L
            up = np.zeros(B * L)
            up[::L] = x * g * L  # zero-stuff, compensate gain
            up, self.zi_up = signal.sosfilt(self.sos, up, zi=self.zi_up)
            up = self._shape(up)
            up, self.zi_down = signal.sosfilt(self.sos, up, zi=self.zi_down)
            y = up[::L]
        return self._dc_block(y) * lv

    def _dc_block(self, y):
        out, (self._dc_x, self._dc_y) = _dc_block(y, self._dc_x, self._dc_y)
        return out


def _dc_block(x, x1, y1, r=0.995):
    """[AI] y[n] = x[n] - x[n-1] + r*y[n-1], state carried across blocks."""
    b, a = [1.0, -1.0], [1.0, -r]
    zi = [-x1 + r * y1]  # lfilter state equivalent to previous sample pair
    y, _ = signal.lfilter(b, a, x, zi=zi)
    return y, (x[-1], y[-1])


# Presets (curve, gain, level). Tune by ear.
PRESETS = {
    "buffer": dict(curve="soft", gain=0.2, level=1.0),   # TODO(YOU): true unity buffer?
    "od_low": dict(curve="soft", gain=3.0, level=0.6),
    "od_mid": dict(curve="soft", gain=10.0, level=0.5),
    "fuzz": dict(curve="hard", gain=40.0, level=0.3),
}
