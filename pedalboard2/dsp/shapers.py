"""Memoryless waveshaping curves (all vectorised, operate on arrays).

A waveshaper maps each sample through a nonlinear transfer curve y = f(x).
Symmetric curves create odd harmonics; asymmetric ones add even harmonics
(the "tube" character).  Run them oversampled to limit aliasing.
"""
import numpy as np


# Smooth symmetric saturation, output limited to +-1.
def soft_tanh(u):
    return np.tanh(u)


# The two halves saturate at different levels, so the waveform is lopsided.
# DIFFERS from pedalboard/: pedalboard/ computes the positive and negative branches as separate arrays, then selects with np.where.
# Same output; here it is one expression.
def asym_tanh(u, a=1.3):
    """tanh for u>=0, a*tanh(u/a) for u<0: same slope at 0, negative half
    saturates later (at -a) -> even harmonics, tube-like."""
    return np.where(u >= 0.0, np.tanh(u), a * np.tanh(u / a))


# Rational soft clip: approaches +-1 more slowly than tanh, so it stays 'rounder' at moderate drive.
def diode_soft(u):
    """u/(1+|u|): gentler knee than tanh, a classic soft clipper."""
    return u / (1.0 + np.abs(u))


# Flat-tops anything beyond the limits: harsh, with strong high harmonics.
def hard_clip(u, lo=-1.0, hi=1.0):
    return np.clip(u, lo, hi)
