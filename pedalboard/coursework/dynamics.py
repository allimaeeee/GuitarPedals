# Copied from FinalComposition/src/dynamics.py (my own code). Only the imports were changed.
# Feeds: pedals/compressor.py and pedals/gate.py. `_compress_gain` is the soft-knee gain computer with
# attack/release smoothing (the same one-pole pattern a gate needs). It restarts its state (prev = 0)
# on every call and hardcodes 44100: a pedal must carry `prev` between blocks and use its own `sr`.
"""Master-bus dynamics: a feed-forward compressor and a lookahead peak limiter."""
import numpy as np
from numba import njit
from scipy.ndimage import minimum_filter1d, uniform_filter1d
SR = 44100   # was: from config import SR

@njit(cache=True)
def _compress_gain(level_db, thr, ratio, knee, att, rel):
    """Per-sample gain reduction in dB (>= 0): soft-knee static curve, then
    attack/release smoothing of the reduction."""
    n = len(level_db)
    gr = np.empty(n)
    prev = 0.0
    a_att = np.exp(-1.0 / (att * 44100.0))
    a_rel = np.exp(-1.0 / (rel * 44100.0))
    slope = 1.0 - 1.0 / ratio
    for i in range(n):
        over = level_db[i] - thr
        if 2.0 * over < -knee:
            tgt = 0.0
        elif 2.0 * abs(over) <= knee:
            tgt = slope * (over + knee / 2.0) ** 2 / (2.0 * knee)
        else:
            tgt = slope * over
        a = a_att if tgt > prev else a_rel
        prev = a * prev + (1.0 - a) * tgt
        gr[i] = prev
    return gr

def bus_compress(x, thr_db=-20.0, ratio=2.5, knee_db=8.0, attack=0.020, release=0.180, makeup_db=0.0):
    """Stereo-linked compressor on a (n, 2) array."""
    level = 20.0 * np.log10(np.max(np.abs(x), axis=1) + 1e-9)
    gr = _compress_gain(level, thr_db, ratio, knee_db, attack, release)
    return x * (10.0 ** ((makeup_db - gr) / 20.0))[:, None]

def limit(x, ceiling_db=-1.0, lookahead_ms=5.0):
    """Lookahead peak limiter: the gain needed to stay under the ceiling is
    spread over ``lookahead_ms`` (min-filter then moving average), so it is
    already down when the peak arrives and never clicks."""
    ceil = 10.0 ** (ceiling_db / 20.0)
    peak = np.max(np.abs(x), axis=1)
    need = np.minimum(1.0, ceil / (peak + 1e-12))
    size = int(lookahead_ms * 1e-3 * SR) | 1
    g = uniform_filter1d(minimum_filter1d(need, size), size)
    return x * g[:, None]
