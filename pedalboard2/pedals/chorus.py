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
    # One mono input becomes two output channels, each with its own LFO phase.
    stereo_out = True

    # depth = how far the delay swings, delay = its centre, spread = left/right LFO offset.
    def _setup(self):
        self.add("rate", 0.8, min=0.05, max=8.0, unit="Hz")
        self.add("depth_ms", 3.0, min=0.0, max=8.0, unit="ms")
        self.add("delay_ms", 12.0, min=4.0, max=30.0, unit="ms")
        self.add("mix", 0.5, min=0.0, max=1.0)
        self.add("spread", 1.0, min=0.0, max=1.0)

    # 50 ms of buffer is enough for the max 30 ms delay plus modulation.
    # DIFFERS from pedalboard/: pedalboard/ uses the shared LFO class (pedals/_lfo.py) and wave() for the phase and sine;
    # here the phase accumulator and np.sin are written inline (self._phase).
    def _prepare(self):
        self.buf = np.zeros((self.nch, pow2_at_least(int(0.05 * self.sr))))
        self._wet = np.zeros((self.nch, self.max_block))
        self._d = np.zeros((self.nch, self.max_block))

    def _reset(self):
        self.buf[:] = 0.0
        self.wpos = 0
        self._phase = 0.0

    # LFO phase for each sample (accumulated, so it continues across blocks).
    def _process(self, x, n):
        P = self.params
        ph = self._phase + np.cumsum(P["rate"].tick(n) / self.sr)
        self._phase = float(ph[-1] % 1.0)
        depth = P["depth_ms"].tick(n)
        base = P["delay_ms"].tick(n)
        off = P["spread"].tick(n) * 0.5
        # Delay time per channel in ms; the right channel's LFO is shifted by `spread` for width.
        d = self._d[:, :n]
        # DIFFERS from pedalboard/: pedalboard/ loops over channels and shifts the right channel's LFO by spread * 0.5 cycles via wave();
        # here both channels are filled directly with np.sin. Same result.
        d[0] = base + depth * np.sin(2 * np.pi * ph)
        d[1] = base + depth * np.sin(2 * np.pi * (ph + off))
        # ms -> samples; never below 3 samples, which the Hermite interpolator needs.
        d *= self.sr / 1000.0
        np.maximum(d, 3.0, out=d)
        # Read the modulated delay line.
        wet = self._wet[:, :n]
        self.wpos = modulated_delay_kernel(x, self.buf, self.wpos, d, wet)
        mix = P["mix"].tick(n)
        out = self._out[:, :n]
        # Crossfade written as x + (wet - x) * mix.
        np.subtract(wet, x, out=out)
        out *= mix
        out += x
        return out
