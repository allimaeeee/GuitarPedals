"""Noise gate.

The envelope logic (ch. 13).  Mutes the signal when it falls below a threshold, with smooth opening and closing
so the gate does not click.  Per sample (state kept between blocks, so output does not depend on the block size):
  1. a channel-linked peak follower on |x| (fast attack, ~20 ms release) gives the level in dB
  2. the gate opens when the level is above threshold_db and closes when it falls below
     threshold_db - hysteresis_db, after a hold time; target gain = 1 (open) or the range_db floor (closed)
  3. the gain is smoothed with one-pole attack/release coefficients, exp(-1 / (t * fs)) as in
     coursework/dynamics.py _compress_gain, chosen by whether the target is above the previous gain
  4. y = x * gain
"""
import numpy as np

from ..core import Pedal, register
from ..dsp._jit import jit
from ..dsp.envelope import ms_to_coef  # one-pole coefficient from milliseconds


@jit
def gate_kernel(x, thr, hyst, a_att, a_rel, hold, floor, a_det, st, y):
    """st = [envelope, gain, open (0/1), hold counter in samples]; thr / hyst / floor are in dB (arrays of length n or 1)."""
    C, n = x.shape
    env, gain, is_open, held = st[0], st[1], st[2], st[3]
    for i in range(n):
        t = thr[i] if thr.shape[0] > 1 else thr[0]
        h = hyst[i] if hyst.shape[0] > 1 else hyst[0]
        fl = floor[i] if floor.shape[0] > 1 else floor[0]
        v = 0.0                                       # linked level: the loudest channel
        for c in range(C):
            if abs(x[c, i]) > v:
                v = abs(x[c, i])
        if v > env:                                   # follower: instant attack, one-pole release
            env = v
        else:
            env = a_det * env + (1.0 - a_det) * v
        level = 20.0 * np.log10(env + 1e-9)
        if level > t:                                 # open, and re-arm the hold timer while the signal is loud
            is_open = 1.0
            held = hold
        elif is_open > 0.5 and level < t - h:         # below the lower threshold: wait out the hold, then close
            if held > 0.0:
                held -= 1.0
            else:
                is_open = 0.0
        target = 1.0 if is_open > 0.5 else 10.0 ** (fl / 20.0)
        a = a_att if target > gain else a_rel         # opening uses the attack time, closing the release time
        gain = a * gain + (1.0 - a) * target
        for c in range(C):
            y[c, i] = x[c, i] * gain
    st[0], st[1], st[2], st[3] = env, gain, is_open, held


@register
class NoiseGate(Pedal):
    def _setup(self):
        self.add("threshold_db", -50.0, min=-90.0, max=0.0, unit="dB")
        self.add("hysteresis_db", 4.0, min=0.0, max=24.0, unit="dB")
        self.add("attack_ms", 1.0, min=0.05, max=100.0, unit="ms")
        self.add("hold_ms", 50.0, min=0.0, max=1000.0, unit="ms")
        self.add("release_ms", 100.0, min=1.0, max=2000.0, unit="ms")
        self.add("range_db", -80.0, min=-96.0, max=0.0, unit="dB")

    def _prepare(self):
        self._det = float(ms_to_coef(20.0, self.sr))          # detector release (20 ms)

    def _reset(self):
        self.st = np.array([0.0, 1.0, 1.0, 0.0])             # envelope, gain, open flag, hold counter

    def _process(self, x, n):
        P = self.params
        out = self._out[:, :n]
        gate_kernel(x, P["threshold_db"].tick(n, True), P["hysteresis_db"].tick(n, True),
                    float(ms_to_coef(P["attack_ms"].value, self.sr)),
                    float(ms_to_coef(P["release_ms"].value, self.sr)),
                    P["hold_ms"].value * 1e-3 * self.sr, P["range_db"].tick(n, True), self._det, self.st, out)
        return out
