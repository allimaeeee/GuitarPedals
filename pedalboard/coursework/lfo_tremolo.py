"""Oscillators, LFO phase and tremolo (my own code).

Feeds: pedals/_lfo.py (LFO phase accumulator) and pedals/tremolo.py.
- osc: from envelope.py. Takes a global sample index n, so blocks stitched end-to-end stay phase-continuous.
- tremolo_gain: from Assignment 5 soundbath.ipynb. (1-depth) + depth*lfo with lfo in [0, 1].
- osc_variable_rate: from Class/pcm-06-fm.ipynb (renamed from `osc`). Integrates a per-sample frequency array
  (theta += omega*dt), which is how an LFO whose rate changes smoothly must be built; the commented
  np.cumsum version in the notebook is the vectorised form.
"""
import numpy as np
import pyquist as pq

F_S = 44100
SR = 44100


def osc(f_0: float, N: int, n: int = 0) -> pq.Audio:
    """A sine oscillator.

    Synthesizes ``N`` samples of a sinusoid at ``f_0`` Hz, as if starting
    from global sample index ``n`` (so blocks stitched end-to-end stay
    phase-continuous).
    """
    t = (n + np.arange(N)) / F_S
    return pq.Audio(np.sin(2.0 * np.pi * f_0 * t), F_S)


def tremolo_gain(depth: np.ndarray, rate_hz: float, sr: int = SR) -> np.ndarray:
    """AM gain that swings between (1 - depth) and 1.

    From [COV cell 5] _voice: ``(1 - depth) + depth * lfo`` with
    ``lfo = 0.5 + 0.5*sin(2*pi*rate*t)``. CHANGED: ``depth`` is an array, so the
    depth itself is enveloped over the note (the course's "tremolo" technique).
    """
    t = np.arange(len(depth)) / sr
    lfo = 0.5 + 0.5 * np.sin(2.0 * np.pi * rate_hz * t)
    return (1.0 - depth) + depth * lfo


def osc_variable_rate(f: np.ndarray, f_s: int = 44100) -> pq.Audio:
    dt = 1/f_s
    omega = 2 * np.pi * f
    N = len(f)
    x = [0.0] * N
    theta = 0.0
    for i in range(N):
        x[i] = np.sin(theta)
        theta += omega[i] * dt
        theta = np.mod(theta, 2.0 * np.pi)
    return pq.Audio(np.array(x), f_s)
