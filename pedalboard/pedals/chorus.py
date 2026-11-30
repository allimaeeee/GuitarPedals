"""Chorus.

TODO(YOU): modulated delay line (ch. 12/13).  Each channel reads a short delay line whose delay is swept by an LFO:
delay = delay_ms + depth_ms * lfo (fractional read).  Mixing the moving copy with the dry signal gives the
detuned "ensemble" shimmer.  The right channel's LFO is offset by spread * 0.5 cycle for a wide stereo image
(mono in -> stereo out).  Needs pedals/_lfo.py and dsp/delayline.py modulated_delay_kernel (both yours).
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
        # TODO(YOU): allocate the ring buffer and an LFO
        raise NotImplementedError("TODO(YOU): Chorus._prepare")

    def _reset(self):
        # TODO(YOU): zero the buffer, write position and LFO phase
        raise NotImplementedError("TODO(YOU): Chorus._reset")

    def _process(self, x, n):
        # TODO(YOU): delay array in samples from the LFO -> modulated_delay_kernel -> dry/wet mix -> self._out[:, :n]
        raise NotImplementedError("TODO(YOU): Chorus._process")
