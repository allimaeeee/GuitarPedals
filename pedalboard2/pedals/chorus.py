"""Chorus.

DSP: each channel reads a short **modulated delay line** (base ``delay_ms``,
swept by +-``depth_ms`` with a sine LFO; fractional delays via Hermite
interpolation).  Mixing the moving (slightly pitch-modulated) copy with the dry
signal creates the characteristic detuned "ensemble" shimmer.  The right
channel's LFO is offset by ``spread * 0.5`` cycle, which decorrelates the two
sides for a wide stereo image.  Mono-in -> stereo-out.  The LFO phase is a
persistent accumulator, so blocks join seamlessly.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import modulated_delay_kernel, pow2_at_least


@register
class Chorus(Pedal):
    stereo_out = True

    def _setup(self):
        self.add("rate", 0.8, min=0.05, max=8.0, unit="Hz")
        self.add("depth_ms", 3.0, min=0.0, max=8.0, unit="ms")
        self.add("delay_ms", 12.0, min=4.0, max=30.0, unit="ms")
        self.add("mix", 0.5, min=0.0, max=1.0)
        self.add("spread", 1.0, min=0.0, max=1.0)

    def _prepare(self):
        self.buf = np.zeros((self.nch, pow2_at_least(int(0.05 * self.sr))))
        self._wet = np.zeros((self.nch, self.max_block))
        self._d = np.zeros((self.nch, self.max_block))

    def _reset(self):
        self.buf[:] = 0.0
        self.wpos = 0
        self._phase = 0.0

    def _process(self, x, n):
        P = self.params
        ph = self._phase + np.cumsum(P["rate"].tick(n) / self.sr)
        self._phase = float(ph[-1] % 1.0)
        depth = P["depth_ms"].tick(n)
        base = P["delay_ms"].tick(n)
        off = P["spread"].tick(n) * 0.5
        d = self._d[:, :n]
        d[0] = base + depth * np.sin(2 * np.pi * ph)
        d[1] = base + depth * np.sin(2 * np.pi * (ph + off))
        d *= self.sr / 1000.0
        np.maximum(d, 3.0, out=d)
        wet = self._wet[:, :n]
        self.wpos = modulated_delay_kernel(x, self.buf, self.wpos, d, wet)
        mix = P["mix"].tick(n)
        out = self._out[:, :n]
        np.subtract(wet, x, out=out)
        out *= mix
        out += x
        return out
