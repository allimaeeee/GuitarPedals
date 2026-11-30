"""Resonant state-variable filter (LP / BP / HP / notch).

DSP: a zero-delay-feedback (trapezoidal) state-variable filter, see
dsp/svf.py.  Cutoff is smoothed in the log domain (so sweeps are
perceptually even) and converted to ``g = tan(pi fc / sr)`` per sample; the
resonance is ``Q = 1/k``.  Band-pass has 0 dB peak gain.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.svf import SVF


@register
class Filter(Pedal):
    def _setup(self):
        self.add("mode", "lowpass", choices=["lowpass", "bandpass", "highpass", "notch"])
        self.add("cutoff", 1000.0, min=20.0, max=20000.0, unit="Hz", log=True, smoothing_ms=25.0)
        self.add("resonance", 0.707, min=0.5, max=30.0, smoothing_ms=25.0)
        self.add("mix", 1.0, min=0.0, max=1.0)

    def _prepare(self):
        self.svf = SVF(self.sr, self.nch)

    def _reset(self):
        self.svf.reset()

    def _process(self, x, n):
        P = self.params
        out = self._out[:, :n]
        self.svf.run(x, out, P["cutoff"].tick(n, True), P["resonance"].tick(n, True), P["mode"].value)
        mix = P["mix"].tick(n)
        out *= mix
        out += x * (1.0 - mix)
        return out
