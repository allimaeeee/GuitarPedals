"""Assignment 8: Karplus-Strong string (my own code, copied unchanged from
Assignment8/ICMF26Assignment08.ipynb).

Feeds: demos (a guitar-like test signal), and the feedback structure of pedals/delay.py:
ks_filter is y[n] = x[n] + g*(y[n-M] + y[n-M-1])/2, i.e. a delay line with feedback and a low-pass in the loop.
ks_init / task5_ks_block show how to carry delay-line state (buffer, pointer, previous sample) between blocks.
"""
import numpy as np
import pyquist as pq


def ks_init(frequency: float, duration: float, f_s: int = 44100, seed: int | None = None) -> dict:
    """The starting state of a Karplus-Strong string, plucked with one period of white noise."""
    M = round(f_s / frequency)
    return {
        "x": np.random.default_rng(seed).uniform(-1.0, 1.0, M),  # excitation: x[n] for 0 <= n < M
        "g": 10 ** (-3 * M / (f_s * duration)),                  # decay by about 60 dB over `duration`
        "buffer": np.zeros(M),                                   # the delay line, as a circular buffer
        "i": 0,                                                  # pointer to the oldest sample, y[n - M]
        "previous": 0.0,                                         # the low-pass filter's memory, y[n - M - 1]
        "n": 0,                                                  # samples produced so far
    }


def task5_ks_block(state: dict, N: int) -> np.ndarray:
    """Produce the next N samples of the string in `state`, and save where we left off back into `state`."""
    x = state["x"]
    g = state["g"]
    buffer = state["buffer"]
    M = len(buffer)
    out = np.empty(N)
    done = 0
    while done < N:
        chunk = min(N - done, M)
        n = state["n"]
        i = state["i"]
        index = (i + np.arange(chunk)) % M
        old = buffer[index]
        previous = np.empty(chunk)
        previous[0] = state["previous"]
        previous[1:] = old[:-1]
        x1 = np.zeros(chunk)
        m = max(0, min(chunk, M - n))
        x1[:m] = x[n:n + m]
        y = x1 + 0.5 * g * (old * previous)
        buffer[index] = y
        state["previous"] = old[-1]
        state["i"] = (i + chunk) % M
        state["n"] = n + chunk
        out[done:done + chunk] = y
        done += chunk
    return out


def ks_filter(x: np.ndarray, M: int, g: float, N: int) -> np.ndarray:
    """The Karplus-Strong string as a filter: N samples of y[n] = x[n] + g * (y[n - M] + y[n - M - 1]) / 2."""
    x = np.pad(x, (0, max(0, N - len(x))))[:N]     # x[n] for 0 <= n < N, zero after the input ends
    y = np.zeros(N)
    for n in range(N):
        a = y[n - M] if n >= M else 0.0
        b = y[n - M - 1] if n >= M + 1 else 0.0
        y[n] = x[n] + g * 0.5 * (a + b)
    return y


def task6_commuted_pluck(frequency: float, duration: float, body: np.ndarray,
                        f_s: int = 44100, seed: int | None = None) -> pq.Audio:
    """A plucked string with a guitar body, using commuted synthesis: the body filters the pluck before the string."""
    f = frequency
    ks = duration
    M = round(f_s/ f)
    g = 10 ** (-3 * M / (f_s * ks))
    N = int(ks * f_s)
    noise = np.random.default_rng(seed).uniform(-1,1,M)
    pluck = np.convolve(noise,body)
    y = ks_filter(pluck, M, g, N)
    return pq.Audio(y, f_s)
