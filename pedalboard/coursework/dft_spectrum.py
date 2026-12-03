"""My own DFT / window / spectrum code, copied unchanged.

Feeds: pedalboard/spectro.py (the spectrogram columns).
- task1_dft, task2_hann_window: Assignment 6 (ICMF26Assignment06.ipynb). The DFT is the O(N^2) matrix form; use
  np.fft.rfft for the real thing (task1_dft is the reference to test it against). Note the Hann window here uses
  n - 1 in the denominator (symmetric); grains_stft.hann_window (Assignment 7) uses n (periodic).
- centroid: Assignment 5 (composition.ipynb). Windowed rfft of a slice -> power spectrum -> weighted mean/spread of
  frequency; the same "windowed FFT -> power" steps a spectrogram column needs. (It reads the global SR and takes a
  pq.Audio; SR is defined below.)
See also grains_stft.py: task1_extract_frames (frames of length N at a hop) and task5_stft (frame * Hann ->
rfft -> magnitude and phase), which is the STFT a spectrogram is made of.
"""
import numpy as np
import pyquist as pq

SR = 44100


def task1_dft(x: np.ndarray) -> np.ndarray:
    """DFT of a real signal; returns the N//2 + 1 non-redundant complex bins."""
    N = len(x) #int
    n = np.arange(N) #(1, N)
    k = np.arange(N//2 + 1) #(1, N//2 + 1)
    exp = np.exp(((-1j * 2 * np.pi) * np.outer(k, n))/N)
    return exp @ x


def task2_hann_window(n: int) -> np.ndarray:
    """The Hann window of length n."""
    w = np.arange(n)
    return ( (1/2) * (1 - np.cos( (2 * np.pi * w)/ (n - 1))))


def centroid(audio: pq.Audio, t0: float, t1: float) -> float:
    """Spectral SPREAD (Hz): power-weighted std-dev of frequency between t0 and t1.

    FM sidebands are symmetric about the carrier, so the plain centroid barely
    moves; the spread is what grows as the index (brightness) grows.
    """
    x = audio.as_mono().samples[int(t0 * SR) : int(t1 * SR), 0]
    p = np.abs(np.fft.rfft(x * np.hanning(len(x)))) ** 2
    f = np.fft.rfftfreq(len(x), 1 / SR)
    c = (f * p).sum() / (p.sum() + 1e-12)
    return float(np.sqrt((((f - c) ** 2) * p).sum() / (p.sum() + 1e-12)))
