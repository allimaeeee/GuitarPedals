"""Memoryless waveshaping curves (all vectorised, operate on arrays).

A waveshaper maps each sample through a nonlinear transfer curve y = f(x).
Symmetric curves create odd harmonics; asymmetric ones add even harmonics
(the "tube" character).  The drive pedals run them oversampled (dsp/oversample.py) to limit aliasing.

TODO(YOU): write these four curves.  Each takes and returns a numpy array of the same shape.
Starting point: none in the coursework (these are short); see the proposal's "write myself" list
(hard clip, tanh, wavefold).
"""
import numpy as np


def soft_tanh(u):
    """TODO(YOU): tanh soft clipping."""
    raise NotImplementedError("TODO(YOU): soft_tanh")


def asym_tanh(u, a=1.3):
    """TODO(YOU): asymmetric tube-like curve: same slope at 0, but the negative half saturates later
    (at -a) than the positive half (at +1).  Asymmetry adds even harmonics and a DC offset (the drive
    pedals remove the DC with a high-pass)."""
    raise NotImplementedError("TODO(YOU): asym_tanh")


def diode_soft(u):
    """TODO(YOU): a gentler soft clipper than tanh with a softer knee, e.g. u / (1 + |u|)."""
    raise NotImplementedError("TODO(YOU): diode_soft")


def hard_clip(u, lo=-1.0, hi=1.0):
    """TODO(YOU): clip to [lo, hi]."""
    raise NotImplementedError("TODO(YOU): hard_clip")
