"""Buffer (HF-preserving stage).

A real buffer pedal has a very high input impedance and low output impedance, so
a long cable's capacitance no longer rolls off the pickups' treble.  Digitally
that is: a gentle **DC-blocking high-pass** (8 Hz) and a small **high shelf**
(``restore_db``, default +1.5 dB at 6 kHz) that stands in for the restored top
end, plus an optional touch of ``warmth`` (tanh blend) for the soft output
stage.  At ``restore_db = 0, warmth = 0`` it is transparent apart from the DC
block.  Mostly here for completeness.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.biquad import BiquadChain


@register
class Buffer(Pedal):
    def _setup(self):
        self.add("restore_db", 1.5, min=0.0, max=6.0, unit="dB")
        self.add("warmth", 0.0, min=0.0, max=1.0)

    def _prepare(self):
        self.chain = BiquadChain(["highpass", "highshelf"], self.sr, self.nch)

    def _reset(self):
        self.chain.reset()

    def _process(self, x, n):
        P = self.params
        out = self._out[:, :n]
        self.chain.run(x, out, [8.0, 6000.0], [0.7071, 0.7071], [0.0, P["restore_db"].tick(n, True)])
        w = P["warmth"].tick(n)
        out += w * (np.tanh(out) - out)
        return out
