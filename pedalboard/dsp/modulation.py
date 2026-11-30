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


def allpass_coeff(f, sr):
    """TODO(YOU): coefficient a of the first-order all-pass H(z) = (a + z^-1) / (1 + a z^-1) whose phase is
    -90 degrees at frequency f: a = (tan(pi f / sr) - 1) / (tan(pi f / sr) + 1).  f may be an array;
    clip it to [5 Hz, 0.49 sr] first."""
    raise NotImplementedError("TODO(YOU): allpass_coeff")


def allpass_cascade_kernel(x, a, nst, fb, z, last, y):
    """TODO(YOU): run nst first-order all-pass stages in series (phaser).

    x (C, n) input, a (8, m) coefficient per stage per sample (m == n or 1), fb feedback gain (array of length n or
    1), z (C, 8) the stage states, last (C,) the previous cascade output (for feedback), y (C, n) output.
    Per sample and channel: v = x + fb * last; for each stage s: out = a*v + z[s]; z[s] = v - a*out; v = out.
    Add @jit (from ._jit) once it is correct.  Starting point: coursework/karplus_strong.py ks_filter
    (a per-sample difference equation with state carried between blocks).
    """
    raise NotImplementedError("TODO(YOU): allpass_cascade_kernel")


@jit
def pitch_shift_kernel(x, buf, wpos, ratio, W, phase, y):
    C, n = x.shape
    mask = buf.shape[1] - 1
    p = phase[0]
    for i in range(n):
        r = ratio[i] if ratio.shape[0] > 1 else ratio[0]
        p2 = p + 0.5
        p2 = p2 - np.floor(p2)
        d1 = p * W + 4.0
        d2 = p2 * W + 4.0
        s = np.sin(np.pi * p)
        w1 = s * s
        w2 = 1.0 - w1
        for c in range(C):
            y[c, i] = w1 * read_hermite(buf[c], wpos, d1, mask) + w2 * read_hermite(buf[c], wpos, d2, mask)
            buf[c, wpos & mask] = x[c, i]
        wpos += 1
        p = p + (1.0 - r) / W
        p = p - np.floor(p)
    phase[0] = p
    return wpos
