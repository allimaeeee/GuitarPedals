"""Memoryless waveshaping curves (all vectorised, operate on arrays).

A waveshaper maps each sample through a nonlinear transfer curve y = f(x).
Symmetric curves create odd harmonics; asymmetric ones add even harmonics
(the "tube" character).  The drive pedals run them oversampled (dsp/oversample.py) to limit aliasing.

Each curve takes and returns a numpy array of the same shape.
"""
import numpy as np


def soft_tanh(u):
    """tanh soft clipping: ~linear near 0, flattens towards +-1."""
    return np.tanh(u)


# DIFFERS from pedalboard2/: pedalboard2 writes this as one np.where expression; same output.
def asym_tanh(u, a=1.3):
    """Asymmetric tube-like curve: same slope at 0, but the negative half saturates later
    (at -a) than the positive half (at +1).  Asymmetry adds even harmonics and a DC offset (the drive
    pedals remove the DC with a high-pass)."""
    pos = np.tanh(u)                  # u >= 0: tanh, saturates at +1
    neg = a * np.tanh(u / a)          # u < 0: a*tanh(u/a) has slope 1 at 0 but saturates at -a
    return np.where(u >= 0.0, pos, neg)


def diode_soft(u):
    """A gentler soft clipper than tanh, with a softer knee: u / (1 + |u|)."""
    return u / (1.0 + np.abs(u))


def hard_clip(u, lo=-1.0, hi=1.0):
    """Clip to [lo, hi]."""
    return np.clip(u, lo, hi)
