"""Fuzz (Fuzz-Face-ish).

DSP chain: high-pass at 80 Hz -> huge gain (10-50 dB) -> **gate / starve**
stage (an expander u*|u|/(|u|+g) that squashes quiet signals, giving the
sputtery, gated decay of a dying-battery fuzz) -> **bias** offset -> **hard
asymmetric clipping** (clip to [-0.6, +0.9], so the duty cycle of the square-ish
wave depends on bias) -> **2x oversampled** (applied around the clipper) ->
DC blocker -> tone low-pass (0.5 .. 9 kHz) -> level.
"""
import numpy as np

from ..core import register
from ..dsp.biquad import BiquadChain
from ..dsp.shapers import hard_clip
from ._drive import DrivePedal


@register
class Fuzz(DrivePedal):
    # fuzz = amount of gain, bias = DC offset before clipping, gate = how hard quiet notes are squashed.
    def _setup(self):
        self.add("fuzz", 0.7, min=0.0, max=1.0)
        self.add("bias", 0.0, min=-0.6, max=0.6)
        self.add("gate", 0.2, min=0.0, max=1.0)
        self.add("tone", 0.6, min=0.0, max=1.0)
        self.add("level_db", -6.0, min=-30.0, max=18.0, unit="dB")

    def _prepare_drive(self):
        self.pre = BiquadChain(["highpass"], self.sr, self.nch)

    def _reset_drive(self):
        self.pre.reset()

    # Stage 1: high-pass at 80 Hz removes rumble that would otherwise dominate the huge gain.
    def _process(self, x, n):
        P = self.params
        y = self._out[:, :n]
        self.pre.run(x, y, 80.0, 0.7071)
        # Stage 2: 10 to 50 dB of gain.
        y *= np.power(10.0, (10.0 + 40.0 * P["fuzz"].tick(n)) / 20.0)
        # Stage 3 (at 2x rate): starve/gate expander, bias offset, asymmetric hard clip.
        u = self.os.up(y)
        # u*|u|/(|u|+ga) leaves loud peaks nearly alone but shrinks quiet ones: the gated sputter.
        ga = 0.15 * P["gate"].value
        u = u * np.abs(u) / (np.abs(u) + ga + 1e-12)
        # The bias shifts the waveform before clipping, which changes the duty cycle (and the tone).
        u = hard_clip(u + P["bias"].value, -0.6, 0.9)
        y[:] = self.os.down(u)
        # Stage 4: tone low-pass 0.5..9 kHz, then level.
        fc = 500.0 * np.power(10.0, P["tone"].tick(n, True) * 1.25)
        return self._finish(y, fc, P["level_db"].tick(n))
