"""Chorus.

Modulated delay line (ch. 12/13).  Each channel reads a short delay line whose delay is swept by an LFO:
delay = delay_ms + depth_ms * lfo (fractional read).  Mixing the moving copy with the dry signal gives the
detuned "ensemble" shimmer.  The right channel's LFO is offset by spread * 0.5 cycle for a wide stereo image
(mono in -> stereo out).  Uses pedals/_lfo.py and dsp/delayline.py modulated_delay_kernel.
Needs pedals/_lfo.py and dsp/delayline.py modulated_delay_kernel (both yours).
Starting point: coursework/lfo_tremolo.py (LFO phase) and the linear interpolation in
coursework/realtime_blocks.py task1_realtime_callback (the fractional read is the same idea).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import modulated_delay_kernel, pow2_at_least  # noqa: F401
from ._lfo import LFO, wave  # noqa: F401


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
        self.buf = np.zeros((self.nch, pow2_at_least(int(0.05 * self.sr))))   # 50 ms of delay line
        # DIFFERS from pedalboard2/: pedalboard2 does not use the LFO class here: it keeps a bare self._phase accumulator and calls np.sin directly.
        self.lfo = LFO()
        self._wet = np.zeros((self.nch, self.max_block))
        self._d = np.zeros((self.nch, self.max_block))

    def _reset(self):
        self.buf[:] = 0.0
        self.wpos = 0
        self.lfo.reset()

    def _process(self, x, n):
        P = self.params
        ph = self.lfo.advance(P["rate"].tick(n), self.sr)
        depth = P["depth_ms"].tick(n)
        base = P["delay_ms"].tick(n)
        d = self._d[:, :n]
        # DIFFERS from pedalboard2/: pedalboard2 fills both channels at once with np.sin(2*pi*ph) and np.sin(2*pi*(ph + off)). Same result.
        for c in range(self.nch):
            off = 0.5 * P["spread"].value if c == 1 else 0.0       # right channel's LFO is shifted
            d[c] = base + depth * wave(ph + off, "sine")           # delay in ms
        d *= self.sr / 1000.0                                      # -> samples
        np.maximum(d, 3.0, out=d)                                  # Hermite needs d >= 3
        wet = self._wet[:, :n]
        self.wpos = modulated_delay_kernel(x, self.buf, self.wpos, d, wet)
        out = self._out[:, :n]
        np.subtract(wet, x, out=out)                               # dry + mix * (wet - dry)
        out *= P["mix"].tick(n)
        out += x
        return out
