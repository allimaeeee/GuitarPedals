"""Karplus-Strong test "guitar" + the riff run through every preset.

The pluck generator is a minimal block-vectorised Karplus-Strong string,
adapted from my own Assignment 8 (see citations.md): a delay line of one
period M = sr/f, fed back through y[n] = x[n] + g*(y[n-M] + y[n-M-1])/2, where
the 2-tap average is a low-pass that makes high harmonics die faster, like a
real string.  Because y[n] only depends on samples at least M back, a whole
period can be computed at once with numpy.

Only for testing the pedalboard: the composition has its own instrument.
Run:  python demos/demo_ks_guitar.py   ->  demos/out/dry.wav and one WAV per preset.
"""
from pathlib import Path

import numpy as np
from scipy.signal import lfilter

from pedalboard2 import Board, render

SR = 44100
OUT = Path(__file__).resolve().parent / "out"
PRESETS = Path(__file__).resolve().parent.parent / "pedalboard2" / "presets"


def ks_note(freq, dur, sr=SR, seed=0, brightness=0.4):
    M = int(round(sr / freq))
    g = 10 ** (-3 * M / (sr * dur))                       # about -60 dB after ``dur`` seconds
    N = int(dur * sr)
    rng = np.random.default_rng(seed)
    exc = rng.uniform(-1, 1, M)
    a = 0.85 * (1 - brightness)                              # one-pole low-pass on the pick noise: softer pick
    exc = lfilter([1 - a], [1, -a], exc)
    y = np.zeros(N + M + 1)
    for s in range(0, N, M):
        e = min(s + M, N)
        x = np.zeros(e - s)
        if s == 0:
            x[:] = exc[:e]
        idx = np.arange(s, e) + M                          # shift by M so negative indices are zero
        y[idx] = x + 0.5 * g * (y[idx - M] + y[idx - M - 1])
    out = y[M:M + N]
    return out / (np.abs(out).max() + 1e-12)


def midi_hz(m):
    return 440.0 * 2 ** ((m - 69) / 12)


def riff(sr=SR, bpm=110.0, bars=4):
    """E-minor rock riff: palm-ish single notes, power chords, a little lead line."""
    beat = 60.0 / bpm
    # (beat position, [midi notes], duration in beats, velocity)
    pat = [(0, [40, 47], 1.0, 0.9), (1, [40], 0.5, 0.6), (1.5, [43], 0.5, 0.7), (2, [45, 52], 1.0, 0.9),
           (3, [47], 0.5, 0.7), (3.5, [45], 0.5, 0.7)]
    lead = [(0, [64], 1.0, 0.8), (1, [67], 0.5, 0.8), (1.5, [69], 0.5, 0.8), (2, [71], 1.5, 0.9), (3.5, [69], 0.5, 0.7)]
    events = []
    for b in range(bars):
        for p in (pat, lead if b >= bars // 2 else []):
            for t, notes, d, v in p:
                events.append(((b * 4 + t) * beat, notes, d * beat * 1.8, v))
    total = (bars * 4 * beat) + 2.0
    y = np.zeros(int(total * sr))
    for k, (t, notes, d, v) in enumerate(events):
        for j, m in enumerate(notes):
            n = ks_note(midi_hz(m), max(d, 0.6), sr, seed=k * 7 + j)
            s = int((t + 0.012 * j) * sr)
            y[s:s + len(n)] += 0.45 * v * n[:len(y) - s]
    return 0.5 * y / np.abs(y).max()


def write_wav(path, x, sr=SR):
    import pyquist as pq
    x = np.atleast_2d(x)
    pq.Audio(np.ascontiguousarray(x.T, dtype=np.float32), sr).write(str(path))


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    dry = riff()
    write_wav(OUT / "dry.wav", dry)
    print(f"dry.wav  peak {np.abs(dry).max():.2f}")
    for p in sorted(PRESETS.glob("*.json")):
        board = Board.load(p, sr=SR, channels=1)
        wet = render(board, dry, SR, block=512, tail_sec=3.0)
        peak = np.abs(wet).max()
        wet = wet * (0.7 / peak) if peak > 0.7 else wet      # only turn down, never up
        write_wav(OUT / f"{p.stem}.wav", wet)
        print(f"{p.stem:10s} peak {peak:.2f} (written at {min(peak, 0.7):.2f})  {wet.shape[0]}ch  {wet.shape[1] / SR:.1f}s")
