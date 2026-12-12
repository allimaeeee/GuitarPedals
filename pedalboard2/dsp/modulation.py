"""Kernels for modulation / pitch effects.

``allpass_cascade_kernel``: a cascade of first-order all-pass sections
    H(z) = (a + z^-1) / (1 + a z^-1),   a = (tan(pi f / sr) - 1) / (tan(pi f / sr) + 1)
which has unit gain and a phase that falls from 0 to -180 deg as frequency rises
(-90 deg at ``f``).  Mixing the cascade output with the dry signal makes
notches where the total phase is -180 deg (phaser).  Feedback of the last
stage into the input sharpens the notches.  ``a`` may differ per stage and per
sample.

``pitch_shift_kernel``: delay-line pitch shifter.  Reading a delay line whose
delay changes at ``1 - ratio`` samples per sample plays the signal back at
``ratio`` times the speed (Doppler).  The delay sweeps as a sawtooth over a
window of W samples, so two read taps half a window apart are cross-faded with
sin^2/cos^2 weights to hide each tap's wrap-around.
"""
import numpy as np

from ._jit import jit
from .delayline import read_hermite


# First-order all-pass coefficient for a given break frequency (clamped to a safe range).
def allpass_coeff(f, sr):
    t = np.tan(np.pi * np.clip(f, 5.0, 0.49 * sr) / sr)
    return (t - 1.0) / (t + 1.0)


@jit
# Phaser core. nst all-pass stages in series; a[s, j] is the coefficient of stage s at sample j (m == 1 means static).
# DIFFERS from pedalboard/: identical algorithm; pedalboard/ names the stage output `out` (here `yv`) and documents the shapes.
def allpass_cascade_kernel(x, a, nst, fb, z, last, y):
    C, n = x.shape
    m = a.shape[1]
    for i in range(n):
        j = i if m > 1 else 0
        f = fb[i] if fb.shape[0] > 1 else fb[0]
        for c in range(C):
            # Feed the last output back into the input: more feedback = deeper, narrower notches.
            v = x[c, i] + f * last[c]
            # One all-pass stage in transposed form: output, then update that stage's state z.
            for s in range(nst):
                aj = a[s, j]
                yv = aj * v + z[c, s]
                z[c, s] = v - aj * yv
                v = yv
            last[c] = v
            y[c, i] = v


@jit
# Delay-line pitch shifter: two read heads sweep the delay line like sawtooths, half a cycle apart.
def pitch_shift_kernel(x, buf, wpos, ratio, W, phase, y):
    C, n = x.shape
    mask = buf.shape[1] - 1
    p = phase[0]
    for i in range(n):
        r = ratio[i] if ratio.shape[0] > 1 else ratio[0]
        # p and p2 are the two heads' positions in the sweep (0..1), offset by half a window.
        p2 = p + 0.5
        p2 = p2 - np.floor(p2)
        # Delay in samples for each head (+4 keeps the Hermite read inside valid history).
        d1 = p * W + 4.0
        d2 = p2 * W + 4.0
        # sin^2 / cos^2 weights fade each head out as it wraps around, hiding the jump.
        s = np.sin(np.pi * p)
        w1 = s * s
        w2 = 1.0 - w1
        for c in range(C):
            y[c, i] = w1 * read_hermite(buf[c], wpos, d1, mask) + w2 * read_hermite(buf[c], wpos, d2, mask)
            buf[c, wpos & mask] = x[c, i]
        wpos += 1
        # Moving the delay by (1 - ratio) per sample changes playback speed to `ratio` (the Doppler effect).
        p = p + (1.0 - r) / W
        p = p - np.floor(p)
    phase[0] = p
    return wpos
