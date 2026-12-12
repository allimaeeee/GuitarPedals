"""Envelope followers and time-constant helpers.

A one-pole follower with separate attack and release coefficients,

    e[n] = c * e[n-1] + (1 - c) * |x[n]|,   c = attack coef if |x| > e else release coef,

where a time constant of T ms maps to ``c = exp(-1 / (T * 1e-3 * sr))``.
"""
import numpy as np

from ._jit import jit


# Time constant in ms -> one-pole coefficient (closer to 1 = slower). Floored at 1 microsecond to avoid divide-by-zero.
def ms_to_coef(ms, sr):
    ms = np.maximum(np.asarray(ms, dtype=np.float64), 1e-3)
    return np.exp(-1.0 / (ms * 1e-3 * sr))


@jit
# Envelope follower: tracks the loudest channel's |x|, rising with the attack coefficient and falling with the release one.
def follower_kernel(x, att, rel, state, out):
    """Linked (max over channels) peak follower.  state is a length-1 array."""
    C, n = x.shape
    e = state[0]
    for i in range(n):
        a = att[i] if att.shape[0] > 1 else att[0]
        r = rel[i] if rel.shape[0] > 1 else rel[0]
        # v = loudest absolute sample across channels (linked detection, so stereo images do not shift).
        v = 0.0
        for c in range(C):
            ax = abs(x[c, i])
            if ax > v:
                v = ax
        # Signal above the envelope: attack. Otherwise: release.
        if v > e:
            e = a * e + (1.0 - a) * v
        else:
            e = r * e + (1.0 - r) * v
        out[i] = e
    state[0] = e


@jit
# Generic one-pole low-pass for control signals (coef may be per-sample or a single value).
def smooth_kernel(target, coef, state, out):
    """Plain one-pole smoother of a control signal."""
    e = state[0]
    for i in range(target.shape[0]):
        c = coef[i] if coef.shape[0] > 1 else coef[0]
        e = c * e + (1.0 - c) * target[i]
        out[i] = e
    state[0] = e


@jit
# Different rise/fall speeds, e.g. to imitate a photocell that lights quickly but fades slowly.
def asym_smooth_kernel(target, rise, fall, state, out):
    """One-pole smoother with different rise and fall coefficients
    (a lamp / photocell warming up fast and cooling slowly)."""
    e = state[0]
    for i in range(target.shape[0]):
        c = rise if target[i] > e else fall
        e = c * e + (1.0 - c) * target[i]
        out[i] = e
    state[0] = e
