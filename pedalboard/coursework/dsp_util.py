# Copied from FinalComposition/src/dsp_util.py (my own code). Only the imports were changed.
# Feeds: pedals/filter.py and pedals/wah.py (reference only; svf_lowpass is a TPT state-variable
# filter with a per-sample cutoff array).
"""Small DSP helpers shared by the instruments (numpy + numba)."""
import numpy as np
from numba import njit
from scipy import signal
SR = 44100   # was: from config import SR

def fade_out(x, ms=15.0):
    """Linear fade on the last ``ms`` of ``x`` (in place) to avoid clicks."""
    n = min(len(x), int(ms * 1e-3 * SR))
    if n > 0:
        x[-n:] *= np.linspace(1.0, 0.0, n)
    return x

def fade_in(x, ms=1.0):
    n = min(len(x), int(ms * 1e-3 * SR))
    if n > 0:
        x[:n] *= np.linspace(0.0, 1.0, n)
    return x

def polyblep_saw(freq, t, phase0=0.0):
    """Band-limited sawtooth: naive saw with a PolyBLEP correction at each
    discontinuity, which removes most of the aliasing of the naive saw."""
    dt = freq / SR
    ph = (freq * t + phase0) % 1.0
    y = 2.0 * ph - 1.0
    m = ph < dt
    x = ph[m] / dt
    y[m] -= 2 * x - x * x - 1.0
    m = ph > 1.0 - dt
    x = (ph[m] - 1.0) / dt
    y[m] -= x * x + 2 * x + 1.0
    return y

@njit(cache=True)
def svf_lowpass(x, cutoff, q):
    """Resonant low-pass (TPT state-variable filter, Zavalishin) with a
    per-sample ``cutoff`` array, so the filter can sweep without clicks."""
    n = len(x)
    y = np.empty(n)
    ic1 = 0.0
    ic2 = 0.0
    k = 1.0 / q
    for i in range(n):
        g = np.tan(np.pi * min(cutoff[i], 0.45 * 44100.0) / 44100.0)
        a1 = 1.0 / (1.0 + g * (g + k))
        a2 = g * a1
        a3 = g * a2
        v3 = x[i] - ic2
        v1 = a1 * ic1 + a2 * v3
        v2 = ic2 + a2 * ic1 + a3 * v3
        ic1 = 2.0 * v1 - ic1
        ic2 = 2.0 * v2 - ic2
        y[i] = v2
    return y

def butter_sos(kind, freq, order=4):
    return signal.butter(order, freq, btype=kind, fs=SR, output="sos")
