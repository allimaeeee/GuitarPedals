"""Zero-delay-feedback (TPT) state-variable filter.

After Andrew Simper / Vadim Zavalishin (*The Art of VA Filter Design*).  One
integrator pair with trapezoidal integration gives simultaneous low-pass,
band-pass, high-pass and notch outputs.  Unlike the Chamberlin SVF it stays
accurate and stable when the cutoff is modulated per sample (wah, filter
sweeps) and for any Q > 0.

    g = tan(pi fc / sr)     k = 1 / Q
    v1 = band-pass state, v2 = low-pass state
"""
import numpy as np

from ._jit import jit

LP, BP, HP, NOTCH = 0, 1, 2, 3
MODES = {"lowpass": LP, "bandpass": BP, "highpass": HP, "notch": NOTCH}


def cutoff_to_g(fc, sr):
    return np.tan(np.pi * np.clip(fc, 5.0, 0.49 * sr) / sr)


@jit
def svf_kernel(x, g, k, mode, ic, y):
    """x (C,n); g,k length n or 1; ic (C,2) integrator states; y (C,n).

    Band-pass output is scaled by k so its peak gain is 0 dB at any Q.
    """
    C, n = x.shape
    mg = g.shape[0]
    mk = k.shape[0]
    for i in range(n):
        gi = g[i] if mg > 1 else g[0]
        ki = k[i] if mk > 1 else k[0]
        a1 = 1.0 / (1.0 + gi * (gi + ki))
        a2 = gi * a1
        a3 = gi * a2
        for c in range(C):
            xi = x[c, i]
            v3 = xi - ic[c, 1]
            v1 = a1 * ic[c, 0] + a2 * v3
            v2 = ic[c, 1] + a2 * ic[c, 0] + a3 * v3
            ic[c, 0] = 2.0 * v1 - ic[c, 0]
            ic[c, 1] = 2.0 * v2 - ic[c, 1]
            if mode == 0:
                y[c, i] = v2
            elif mode == 1:
                y[c, i] = ki * v1
            elif mode == 2:
                y[c, i] = xi - ki * v1 - v2
            else:
                y[c, i] = xi - ki * v1


class SVF:
    def __init__(self, sr, channels):
        self.sr = sr
        self.ic = np.zeros((channels, 2))

    def reset(self):
        self.ic[:] = 0

    def run(self, x, y, fc, q, mode):
        g = np.atleast_1d(cutoff_to_g(np.asarray(fc, dtype=np.float64), self.sr))
        k = np.atleast_1d(1.0 / np.maximum(np.asarray(q, dtype=np.float64), 0.05))
        svf_kernel(x, np.ascontiguousarray(g), np.ascontiguousarray(k),
                   MODES[mode] if isinstance(mode, str) else int(mode), self.ic, y)
        return y
