# Copied from FinalComposition/src/reverb_ir.py (my own code). Only the imports were changed.
# Feeds: dsp/ir_synth.py `reverb_ir` and pedals/reverb.py. `make_ir` is the origin of the IR design;
# `reverb` convolves a whole signal at once (the pedal does it block by block).
"""Convolution reverb with an impulse response for exponentially decaying noise. """
import numpy as np
from scipy import signal
SR = 44100   # was: from config import SR
from .convolution import task4_convolve_fft

def make_ir(decay_s=5.5, predelay_ms=18.0, damping=0.55, seed=622, sr=SR):
    """Stereo IR, shape (n, 2), unit energy per channel."""
    rng = np.random.default_rng(seed)
    n = int((decay_s * 1.15) * sr)
    t = np.arange(n) / sr
    env = 10.0 ** (-3.0 * t / decay_s)                  # -60 dB at t = decay_s
    ir = np.zeros((n, 2))
    for ch in range(2):
        noise = rng.standard_normal(n) * env
        # darker as it decays: blend a bright and a dark copy by time
        dark = signal.sosfilt(signal.butter(2, 900.0 + 3000.0 * (1.0 - damping), "low", fs=sr, output="sos"), noise)
        bright = signal.sosfilt(signal.butter(2, 9000.0, "low", fs=sr, output="sos"), noise)
        mix = np.clip(t / (0.35 * decay_s), 0.0, 1.0)
        ir[:, ch] = (1.0 - mix) * bright + mix * dark
    ir[: int(0.003 * sr)] *= np.linspace(0, 1, int(0.003 * sr))[:, None]    # soft onset
    ir = np.vstack([np.zeros((int(predelay_ms * 1e-3 * sr), 2)), ir])
    return ir / np.sqrt((ir ** 2).sum(axis=0, keepdims=True))

def reverb(x, **kw):
    """Convolve mono ``x`` (n,) with the synthesised IR (my Assignment 6 FFT convolution) -> wet (n, 2), same length."""
    ir = make_ir(**kw)
    return np.stack([task4_convolve_fft(x, ir[:, c])[: len(x)] for c in range(2)], axis=1)
