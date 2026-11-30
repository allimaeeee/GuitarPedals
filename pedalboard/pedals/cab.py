"""Cabinet simulator.

TODO(YOU): block convolution with a carried tail (ch. 9, 10).  The speaker cabinet is applied by convolving the
signal with an impulse response (IR).  np.convolve(x, ir) of one block has len(x)+len(ir)-1 samples:
  - add the saved tail into the first part of the output
  - output the first len(x) samples
  - save the remainder as the new tail
`voicing` and `brightness` change the IR: override `_on_switch(self, name)` to rebuild it (the base class then
cross-fades from the old setting for you).
Test: the result must equal one big np.convolve over the whole signal for any block size.
Once yours is correct, swap in dsp/fft_conv.PartitionedConvolver (provided: FFT, zero latency) when the profiler
shows direct convolution is too slow (2048 taps).  The IR comes from dsp/ir_synth.cab_ir (provided; _cab below).
Starting point: coursework/convolution.py (task3_convolve is the reference, task4_convolve_fft the FFT version).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.fft_conv import PartitionedConvolver  # noqa: F401  (provided; swap in after your direct version works)
from ..dsp.ir_synth import CAB_VOICINGS, cab_ir
from functools import lru_cache

@lru_cache(maxsize=32)
def _cab(sr, voicing, brightness):
    """(provided) the synthesised IR: a minimum-phase impulse response of ~2048 taps from an EQ curve."""
    return cab_ir(sr, voicing, int(round(2048 * sr / 44100)), brightness)


@register
class Cab(Pedal):
    def _setup(self):
        self.add("voicing", "4x12", choices=list(CAB_VOICINGS))
        self.add("brightness", 0.0, min=-1.0, max=1.0, switch=True)
        self.add("mix", 1.0, min=0.0, max=1.0)

    def _prepare(self):
        # TODO(YOU): ir = _cab(self.sr, voicing, brightness); self.tail = np.zeros((self.nch, len(ir) - 1))
        raise NotImplementedError("TODO(YOU): Cab._prepare")

    def _reset(self):
        # TODO(YOU): zero the carried tail
        raise NotImplementedError("TODO(YOU): Cab._reset")

    def _process(self, x, n):
        # TODO(YOU): convolve each channel with the IR + carried tail; mix = wet/dry balance -> self._out[:, :n]
        raise NotImplementedError("TODO(YOU): Cab._process")
