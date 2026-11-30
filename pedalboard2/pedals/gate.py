"""Noise gate.

DSP: a peak envelope follower (instant attack, ~20 ms release) measures the
level of the (channel-linked) input in dB.  A two-threshold state machine with
**hysteresis** decides open/closed: it opens when the level rises above
``threshold`` and only starts to close once the level falls below
``threshold - hysteresis``, then waits ``hold`` ms before actually closing
(so decaying notes are not chopped).  The gate gain moves towards 1 (open) or
the ``range`` floor (closed) with one-pole **attack** and **release** times.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp._jit import jit
from ..dsp.envelope import ms_to_coef


@jit
def gate_kernel(x, thr, hyst, att, hold, rel, floor, st, y):
    C, n = x.shape
    env, gain, is_open, hold_cnt = st[0], st[1], st[2], st[3]
    erel = 0.9989  # fixed detector release (~20 ms at 44.1 kHz)
    for i in range(n):
        t = thr[i] if thr.shape[0] > 1 else thr[0]
        h = hyst[i] if hyst.shape[0] > 1 else hyst[0]
        a = att[i] if att.shape[0] > 1 else att[0]
        hd = hold[i] if hold.shape[0] > 1 else hold[0]
        r = rel[i] if rel.shape[0] > 1 else rel[0]
        f = floor[i] if floor.shape[0] > 1 else floor[0]
        v = 0.0
        for c in range(C):
            ax = abs(x[c, i])
            if ax > v:
                v = ax
        env = v if v > env else erel * env + (1.0 - erel) * v
        lvl = 20.0 * np.log10(env + 1e-12)
        if is_open > 0.5:
            if lvl < t - h:
                hold_cnt -= 1.0
                if hold_cnt <= 0.0:
                    is_open = 0.0
            else:
                hold_cnt = hd
        elif lvl > t:
            is_open = 1.0
            hold_cnt = hd
        target = 1.0 if is_open > 0.5 else f
        c_ = a if target > gain else r
        gain = target + c_ * (gain - target)
        for c in range(C):
            y[c, i] = x[c, i] * gain
    st[0], st[1], st[2], st[3] = env, gain, is_open, hold_cnt


@register
class NoiseGate(Pedal):
    def _setup(self):
        self.add("threshold_db", -50.0, min=-90.0, max=0.0, unit="dB")
        self.add("hysteresis_db", 4.0, min=0.0, max=24.0, unit="dB")
        self.add("attack_ms", 1.0, min=0.05, max=100.0, unit="ms")
        self.add("hold_ms", 50.0, min=0.0, max=1000.0, unit="ms")
        self.add("release_ms", 100.0, min=1.0, max=2000.0, unit="ms")
        self.add("range_db", -80.0, min=-96.0, max=0.0, unit="dB")

    def _reset(self):
        self._st = np.array([0.0, 0.0, 0.0, 0.0])  # env, gain, open, hold counter

    def _process(self, x, n):
        P = self.params
        thr = P["threshold_db"].tick(n, True)
        hy = P["hysteresis_db"].tick(n, True)
        att = ms_to_coef(P["attack_ms"].tick(n, True), self.sr)
        hold = P["hold_ms"].tick(n, True) * 1e-3 * self.sr
        rel = ms_to_coef(P["release_ms"].tick(n, True), self.sr)
        fl = np.power(10.0, P["range_db"].tick(n, True) * 0.05)
        out = self._out[:, :n]
        gate_kernel(x, thr, hy, att, hold, rel, fl, self._st, out)
        return out
