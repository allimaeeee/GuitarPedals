"""Assignment 6: convolution (my own code, copied unchanged from
Assignment6/ICMF26Assignment06.ipynb).

Feeds: pedals/cab.py (direct block convolution with a carried tail: np.convolve of one block returns
len(x)+len(h)-1 samples; the extra len(h)-1 samples are the tail that belongs to the NEXT block).
task3_convolve is the reference to test against; task4_convolve_fft is the one-shot FFT version that
dsp/fft_conv.py extends to block-by-block partitioned convolution.
"""
import numpy as np
import pyquist as pq


def task3_convolve(x: np.ndarray, h: np.ndarray, mode: str = "full") -> np.ndarray:
    """Convolution of 1-D x and h, in 'full' or 'valid' mode."""
    N = len(x)
    K = len(h)
    y = np.zeros(N + K - 1)
    for k in range(K):
        y[k:k + N] += h[k] * x
    if mode == "full":
        return y
    if mode == "valid":
        return y[min(N, K) - 1:max(N, K)]  
    return


def task4_convolve_fft(x: np.ndarray, h: np.ndarray) -> np.ndarray:
    """Fast 'full' convolution via the convolution theorem."""
    N = len(x)
    K = len(h)
    lin = N + K - 1
    padX = np.fft.rfft(x, lin)
    padH = np.fft.rfft(h, lin)
    return np.fft.irfft(padX * padH, lin)


def task5_convolution_reverb(dry: pq.Audio, ir: pq.Audio) -> pq.Audio:
    """Convolve a dry sound with a room impulse response."""
    if ir.sample_rate != dry.sample_rate:
        ir = ir.resample(dry.sample_rate)
    d = dry.as_mono()
    i = ir.as_mono()
    d = d.samples[:, 0]
    i = i.samples[:, 0]
    cr = task4_convolve_fft(d, i)[:,None]
    return pq.Audio(cr, dry.sample_rate).normalize()


def task6_filter_via_convolution(x: np.ndarray, filter_fn) -> np.ndarray:
    """Reproduce mystery_filter(x) using only convolution with its impulse response."""
    impulse = np.zeros(44100)
    impulse[0] = 1.0
    h = filter_fn(impulse)
    trunval = np.max(np.abs(h)) * pq.helper.db_to_amplitude(-60.0)
    trun = np.nonzero(np.abs(h) > trunval)[0]
    h = h[:trun[-1] + 1]
    return task4_convolve_fft(x, h)[:len(x)]
