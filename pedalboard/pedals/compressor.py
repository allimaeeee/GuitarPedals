"""Feed-forward compressor.

An RMS-based compressor (ch. 13).
  1. level detector: RMS (one-pole average of x^2, ~10 ms) or peak, on the channel-linked input -> level in dB
  2. static gain computer: above threshold_db the output level rises by 1/ratio dB per input dB; a soft knee of
     width knee_db rounds the corner (Giannoulis, Massberg & Reiss, JAES 2012)
  3. the gain reduction (dB) is smoothed with separate attack (reduction increasing) and release one-pole
     coefficients, as in coursework/dynamics.py _compress_gain -- but the smoother's state is carried between blocks
  4. the gain is applied with makeup_db, and blended with the dry signal by `mix` (parallel compression)
"""
import numpy as np

from ..core import Pedal, register
from ..dsp._jit import jit
from ..dsp.envelope import ms_to_coef


@jit
def compressor_kernel(x, thr, ratio, knee, a_att, a_rel, makeup, mix, peak, a_det, st, y):
    """st = [mean-square, gain reduction in dB].  thr / ratio / knee / makeup / mix are arrays of length n or 1."""
    C, n = x.shape
    ms, gr = st[0], st[1]
    for i in range(n):
        t = thr[i] if thr.shape[0] > 1 else thr[0]
        r = ratio[i] if ratio.shape[0] > 1 else ratio[0]
        k = knee[i] if knee.shape[0] > 1 else knee[0]
        mk = makeup[i] if makeup.shape[0] > 1 else makeup[0]
        mx = mix[i] if mix.shape[0] > 1 else mix[0]
        v = 0.0                                       # linked level: the loudest channel
        for c in range(C):
            if abs(x[c, i]) > v:
                v = abs(x[c, i])
        if peak:
            ms = v * v                                # peak detector: the instantaneous level
        else:
            ms = a_det * ms + (1.0 - a_det) * v * v   # RMS detector: one-pole average of x^2
        level = 10.0 * np.log10(ms + 1e-18)
        over = level - t
        slope = 1.0 - 1.0 / r
        if 2.0 * over < -k:                           # below the knee: no reduction
            tgt = 0.0
        elif 2.0 * abs(over) <= k:                    # inside the knee: quadratic blend
            tgt = slope * (over + k / 2.0) ** 2 / (2.0 * k)
        else:                                         # above the knee: straight line
            tgt = slope * over
        a = a_att if tgt > gr else a_rel              # reduction growing -> attack, shrinking -> release
        gr = a * gr + (1.0 - a) * tgt
        g = 10.0 ** ((mk - gr) / 20.0)
        for c in range(C):
            y[c, i] = x[c, i] + mx * (x[c, i] * g - x[c, i])
    st[0], st[1] = ms, gr


@register
class Compressor(Pedal):
    def _setup(self):
        self.add("threshold_db", -20.0, min=-60.0, max=0.0, unit="dB")
        self.add("ratio", 4.0, min=1.0, max=20.0)
        self.add("attack_ms", 10.0, min=0.1, max=200.0, unit="ms")
        self.add("release_ms", 120.0, min=5.0, max=2000.0, unit="ms")
        self.add("knee_db", 6.0, min=0.0, max=24.0, unit="dB")
        self.add("makeup_db", 0.0, min=-12.0, max=36.0, unit="dB")
        self.add("mix", 1.0, min=0.0, max=1.0)
        self.add("detector", "rms", choices=["rms", "peak"])

    def _prepare(self):
        self._det = float(ms_to_coef(10.0, self.sr))          # RMS window ~10 ms

    def _reset(self):
        self.st = np.zeros(2)                                 # mean-square (detector), gain reduction (dB)

    def _process(self, x, n):
        P = self.params
        out = self._out[:, :n]
        compressor_kernel(x, P["threshold_db"].tick(n, True), P["ratio"].tick(n, True), P["knee_db"].tick(n, True),
                          float(ms_to_coef(P["attack_ms"].value, self.sr)),
                          float(ms_to_coef(P["release_ms"].value, self.sr)),
                          P["makeup_db"].tick(n, True), P["mix"].tick(n, True),
                          P["detector"].value == "peak", self._det, self.st, out)
        return out
