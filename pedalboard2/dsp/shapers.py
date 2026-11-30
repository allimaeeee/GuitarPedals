"""Memoryless waveshaping curves (all vectorised, operate on arrays).

A waveshaper maps each sample through a nonlinear transfer curve y = f(x).
Symmetric curves create odd harmonics; asymmetric ones add even harmonics
(the "tube" character).  Run them oversampled to limit aliasing.
"""
import numpy as np


def soft_tanh(u):
    return np.tanh(u)


def asym_tanh(u, a=1.3):
    """tanh for u>=0, a*tanh(u/a) for u<0: same slope at 0, negative half
    saturates later (at -a) -> even harmonics, tube-like."""
    return np.where(u >= 0.0, np.tanh(u), a * np.tanh(u / a))


def diode_soft(u):
    """u/(1+|u|): gentler knee than tanh, a classic soft clipper."""
    return u / (1.0 + np.abs(u))


def hard_clip(u, lo=-1.0, hi=1.0):
    return np.clip(u, lo, hi)
