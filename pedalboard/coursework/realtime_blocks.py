"""Assignment 8: stateful real-time callback + de-zippering (my own code).

Feeds: core.py (the Pedal base class carries state between blocks the same way: task1 keeps the oscillator
phase in `_phase`) and parameter smoothing (task2_dezipper ramps linearly from last block's value to this
block's; core.Param uses a one-pole ramp instead, which has no end-of-block corner).
"""
import numpy as np


# NOTE: the course's @wrap_synth / @wrap_fader decorators were removed so this imports without the
# assignment's support.py, and `wavetable` is defined here. The function bodies are unchanged.
wavetable = np.sin(2 * np.pi * np.arange(2048) / 2048)
_phase = 0.0
_prev_fader = None


def task1_realtime_callback(data: np.ndarray, f: float | None, B: int, channels: int,
                            f_s: float = 44100) -> None:
    """Fill `data` with the next B samples of the wavetable tone at frequency `f` (silence if `f` is None)."""
    global _phase
    N = len(wavetable)
    if f is None:
        data[:] = 0.0
        _phase = 0.0
        return
    step = N * f / f_s
    pos = _phase + step * np.arange(B)
    i0_raw = np.floor(pos)
    frac = pos - i0_raw
    i0 = i0_raw.astype(np.int64) % N
    i1 = (i0 + 1) % N
    samples = (1.0 - frac) * wavetable[i0] + frac * wavetable[i1]
    data[:] = samples[:, None]  
    _phase = (_phase + step * B) % N


def task2_dezipper(data: np.ndarray, fader: float, N: int, channels: int) -> None:
    """De-zipper the fader on the input signal `data`."""
    global _prev_fader
    if _prev_fader is None:
        _prev_fader = fader
    prevtonext = np.interp(np.arange(1, N + 1), [0, N], [_prev_fader, fader])
    data *= prevtonext[:, None]            # in-place, same gain on every channel
    _prev_fader = fader
