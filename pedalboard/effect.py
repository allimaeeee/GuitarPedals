"""Base Effect class: persistent state, smoothed params, click-free bypass.

Convention: every effect maps a mono float64 block of shape (B,) to a block
of the same shape. All state lives on the object so output is independent of
block size (ch. 4, 10: x_{k+1}, h_{k+1} = f_B(c_k, h_k)).

Ownership key:  [AI]  = drafted by Claude, you read/run/explain it
                [YOU] = marked TODO(YOU), you write it
"""
import numpy as np


class Smoothed:
    """[AI] One-pole smoothed parameter. set() jumps the *target*; next()
    returns a per-sample ramp of length B so knob moves don't click."""

    def __init__(self, value, sr, time_ms=20.0):
        self.target = float(value)
        self.current = float(value)
        # y[n] = y[n-1] + a * (target - y[n-1]),  a = 1 - exp(-1/(tau*sr))
        self.a = 1.0 - np.exp(-1.0 / (time_ms * 1e-3 * sr))

    def set(self, value):
        self.target = float(value)

    def next(self, B):
        if self.current == self.target:
            return np.full(B, self.current)
        # closed form of the one-pole recursion over B samples (vectorized)
        k = np.arange(1, B + 1)
        out = self.target + (self.current - self.target) * (1.0 - self.a) ** k
        self.current = out[-1]
        if abs(self.current - self.target) < 1e-9:
            self.current = self.target
        return out


class Effect:
    def __init__(self, sr=48000, **params):
        self.sr = sr
        self.params = {k: Smoothed(v, sr) for k, v in params.items()}
        self.bypassed = False
        # [AI] bypass crossfade: 0.0 = fully dry, 1.0 = fully wet
        self._wet = Smoothed(1.0, sr, time_ms=10.0)
        self.last_ms = 0.0  # filled by the profiler in graph.py

    # --- control surface (call from any thread; applied at next block) ---
    def set(self, **kw):
        for k, v in kw.items():
            self.params[k].set(v)

    def set_bypass(self, flag: bool):
        self.bypassed = flag
        self._wet.set(0.0 if flag else 1.0)

    def p(self, name, B):
        """Per-sample array for a smoothed parameter."""
        return self.params[name].next(B)

    # --- audio ---
    def process(self, x):
        wet = self._wet.next(len(x))
        if self.bypassed and self._wet.current == 0.0:
            return x  # fully bypassed: skip DSP (state freezes; fine for most pedals)
        y = self._process(x)
        if self._wet.current == 1.0 and not self.bypassed:
            return y
        return wet * y + (1.0 - wet) * x  # equal-gain crossfade, no click

    def _process(self, x):
        raise NotImplementedError
