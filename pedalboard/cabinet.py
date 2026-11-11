"""Cabinet simulator via convolution with an impulse response.

[YOU]  direct-form block convolution with carried tail (ch. 9, 10)
[AI]   FFT overlap-add version, to swap in once yours is correct and the
       profiler shows it is too slow (256-1024 taps).
"""
import numpy as np
from .effect import Effect


class Cabinet(Effect):
    def __init__(self, ir, sr=48000):
        super().__init__(sr)
        self.ir = np.asarray(ir, dtype=float)
        self.tail = np.zeros(len(self.ir) - 1)  # overlap carried to next block

    def _process(self, x):
        # TODO(YOU): y = np.convolve(x, ir) has len(x)+len(ir)-1 samples.
        #  - add self.tail into the first part
        #  - output the first len(x) samples
        #  - save the remainder as the new self.tail
        # Test: result must equal one big np.convolve over the whole signal,
        # for any block size (tests/test_block_invariance.py).
        raise NotImplementedError


def load_ir(path, sr):
    """TODO(YOU): load a freely-licensed or self-measured IR (soundfile),
    resample to sr if needed, trim to 256-1024 taps, normalize."""
    raise NotImplementedError
