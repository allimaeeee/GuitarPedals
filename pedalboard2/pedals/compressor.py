"""Feed-forward compressor.

DSP: (1) a level detector -- either **RMS** (one-pole average of x^2, 10 ms)
or **peak** (instant attack, 50 ms release) -- on the channel-linked input;
(2) a static gain computer in dB with a quadratic **soft knee**
(Giannoulis, Massberg & Reiss, "Digital Dynamic Range Compressor Design",
JAES 2012): above the threshold T the output level rises by 1/ratio dB per dB;
(3) the gain reduction (dB) is smoothed with separate **attack** (reduction
increasing) and **release** one-pole coefficients; (4) make-up gain and a
dry/wet ``mix`` (parallel compression).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp._jit import jit
from ..dsp.envelope import ms_to_coef


@jit
def comp_kernel(x, thr, ratio, knee, att, rel, det_c, use_rms, st, gain):
    C, n = x.shape
    ms, gr = st[0], st[1]
    for i in range(n):
        T = thr[i] if thr.shape[0] > 1 else thr[0]
        R = ratio[i] if ratio.shape[0] > 1 else ratio[0]
        W = knee[i] if knee.shape[0] > 1 else knee[0]
        a = att[i] if att.shape[0] > 1 else att[0]
        r = rel[i] if rel.shape[0] > 1 else rel[0]
        v = 0.0
        for c in range(C):
            s = x[c, i] * x[c, i]
            if s > v:
                v = s
        if use_rms:
            ms = det_c * ms + (1.0 - det_c) * v
            lvl = 10.0 * np.log10(ms + 1e-20)
        else:
            pk = np.sqrt(v)
            ms = pk if pk > ms else 0.999 * ms + 0.001 * pk
            lvl = 20.0 * np.log10(ms + 1e-10)
        over = lvl - T
        if 2.0 * over < -W:
            out_db = lvl
        elif 2.0 * abs(over) <= W:
            out_db = lvl + (1.0 / R - 1.0) * (over + W / 2.0) ** 2 / (2.0 * W)
        else:
            out_db = T + over / R
        target = out_db - lvl  # <= 0
        c_ = a if target < gr else r
        gr = target + c_ * (gr - target)
        gain[i] = 10.0 ** (gr / 20.0)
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
        self._g = np.empty(self.max_block)
        self._det_c = float(np.exp(-1.0 / (0.010 * self.sr)))

    def _reset(self):
        self._st = np.zeros(2)  # detector state, gain reduction (dB)
        self.last_gr_db = 0.0

    def _process(self, x, n):
        P = self.params
        g = self._g[:n]
        knee = np.maximum(P["knee_db"].tick(n, True), 1e-3)
        comp_kernel(x, P["threshold_db"].tick(n, True), P["ratio"].tick(n, True), knee,
                    ms_to_coef(P["attack_ms"].tick(n, True), self.sr),
                    ms_to_coef(P["release_ms"].tick(n, True), self.sr),
                    self._det_c, P["detector"].value == "rms", self._st, g)
        self.last_gr_db = float(self._st[1])
        mk = np.power(10.0, P["makeup_db"].tick(n) * 0.05)
        mix = P["mix"].tick(n)
        out = self._out[:, :n]
        np.multiply(x, g * mk, out=out)
        out *= mix
        out += x * (1.0 - mix)
        return out
