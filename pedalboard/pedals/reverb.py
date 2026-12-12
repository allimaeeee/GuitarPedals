"""Reverb: convolution with a synthesised stereo impulse response.

DSP: the IR is generated in code (dsp/ir_synth.py: decaying noise with
frequency-dependent decay -- lows ring longer than highs, set by ``damping`` --
plus sparse early reflections and a pre-delay) and applied with **zero-latency
uniformly partitioned FFT convolution** (dsp/fft_conv.py), which works block by
block.  Left/right use independent noise, so a mono guitar becomes a wide
stereo wet signal; a stereo input is convolved channel-wise.  ``decay``,
``damping`` and ``predelay_ms`` rebuild the IR, so they are *switch* parameters
(old and new reverb cross-fade); ``mix`` is smoothed.
"""
from functools import lru_cache

import numpy as np

from ..core import Pedal, register
from ..dsp.fft_conv import PartitionedConvolver
from ..dsp.ir_synth import reverb_ir


@lru_cache(maxsize=16)
# Synthesising an IR takes a while, so cache by the (rounded) settings.
def _ir(sr, decay, damping, predelay):
    return reverb_ir(sr, decay, damping, predelay, channels=2)


@register
class Reverb(Pedal):
    # Mono in, stereo out (the two IR channels are different).
    stereo_out = True

    # decay/damping/predelay rebuild the IR, so they are switch params (cross-fade); mix is a normal smoothed param.
    def _setup(self):
        self.add("mix", 0.3, min=0.0, max=1.0)
        self.add("decay_s", 2.0, min=0.2, max=8.0, unit="s", switch=True)
        self.add("damping", 0.5, min=0.0, max=1.0, switch=True)
        self.add("predelay_ms", 12.0, min=0.0, max=120.0, unit="ms", switch=True)

    # Rounding makes slightly different knob values share a cached IR.
    def _build(self):
        P = self.params
        ir = _ir(self.sr, round(P["decay_s"].value, 3), round(P["damping"].value, 3),
                 round(P["predelay_ms"].value, 2))
        self.conv = PartitionedConvolver(ir, 2, P=256)

    # _wet is a stereo scratch buffer for the convolver output.
    def _prepare(self):
        self._build()
        self._wet = np.zeros((2, self.max_block))

    # New IR needed after any switch param changes.
    def _on_switch(self, name):
        self._build()

    def _reset(self):
        self.conv.reset()

    # Wet = input convolved with the room IR.
    def _process(self, x, n):
        wet = self.conv.process(x, self._wet[:, :n])
        mix = self.params["mix"].tick(n)
        out = self._out[:, :n]
        np.multiply(wet, mix, out=out)
        # Dry/wet blend: wet * mix + dry * (1 - mix).
        out += x * (1.0 - mix)
        return out
