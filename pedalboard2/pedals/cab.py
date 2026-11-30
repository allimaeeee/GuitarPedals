"""Cabinet simulator.

DSP: a guitar speaker cabinet behaves like a fixed, steep EQ (low-end
resonance, presence bump, roll-off above ~5 kHz).  The IR is **synthesised
from that EQ curve** (dsp/ir_synth.py): a magnitude curve is drawn from
breakpoints for each ``voicing`` (4x12, 2x12, 1x12, direct), converted to a
minimum-phase impulse response (cepstral method) of ~2048 taps (shorter IRs truncate the
low-end slope and leave a spurious notch near 55 Hz), and applied by
partitioned FFT convolution with a 128-sample direct head (zero latency).
``voicing`` and ``brightness`` rebuild the IR (switch params, cross-faded).
"""
from functools import lru_cache

import numpy as np

from ..core import Pedal, register
from ..dsp.fft_conv import PartitionedConvolver
from ..dsp.ir_synth import CAB_VOICINGS, cab_ir


@lru_cache(maxsize=32)
def _cab(sr, voicing, brightness):
    return cab_ir(sr, voicing, int(round(2048 * sr / 44100)), brightness)


@register
class Cab(Pedal):
    def _setup(self):
        self.add("voicing", "4x12", choices=list(CAB_VOICINGS))
        self.add("brightness", 0.0, min=-1.0, max=1.0, switch=True)
        self.add("mix", 1.0, min=0.0, max=1.0)

    def _build(self):
        ir = _cab(self.sr, self.params["voicing"].value, round(self.params["brightness"].value, 3))
        self.conv = PartitionedConvolver(ir, self.nch, P=128)

    def _prepare(self):
        self._build()
        self._wet = np.zeros((self.nch, self.max_block))

    def _on_switch(self, name):
        self._build()

    def _reset(self):
        self.conv.reset()

    def _process(self, x, n):
        wet = self.conv.process(x, self._wet[:, :n])
        mix = self.params["mix"].tick(n)
        out = self._out[:, :n]
        np.multiply(wet, mix, out=out)
        out += x * (1.0 - mix)
        return out
