"""Cabinet simulator.

Block convolution with a carried tail (ch. 9, 10).  The speaker cabinet is applied by convolving the
signal with an impulse response (IR).  np.convolve(x, ir) of one block has len(x)+len(ir)-1 samples:
  - the saved tail is added into the first part of the output
  - the first len(x) samples are output
  - the remainder is saved as the new tail
`voicing` and `brightness` change the IR: `_on_switch` rebuilds it (the base class cross-fades from the old
setting).
The result equals one big np.convolve over the whole signal for any block size.  dsp/fft_conv.PartitionedConvolver
(FFT, zero latency) can replace the direct convolution if the profiler shows 2048 taps are too slow.
The IR comes from dsp/ir_synth.cab_ir (provided; _cab below).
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

    def _build_ir(self):
        P = self.params
        self.ir = _cab(self.sr, P["voicing"].value, float(P["brightness"].value))

    def _on_switch(self, name):
        self._build_ir()                                          # same length for every voicing, so the tail stays valid

    def _prepare(self):
        self._build_ir()
        self.tail = np.zeros((self.nch, len(self.ir) - 1))

    def _reset(self):
        self.tail[:] = 0.0

    def _process(self, x, n):
        K = len(self.ir)
        out = self._out[:, :n]
        dry_wet = self.params["mix"].tick(n)
        for c in range(self.nch):
            full = np.convolve(x[c], self.ir)                     # n + K - 1 samples
            full[:K - 1] += self.tail[c]                          # the previous blocks' ringing lands here
            self.tail[c] = full[n:]                               # what is left belongs to the next block
            out[c] = x[c] + dry_wet * (full[:n] - x[c])           # mix: 0 = dry, 1 = fully cabinet
        return out
