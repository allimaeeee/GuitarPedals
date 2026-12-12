"""Live spectrogram helpers for the terminal interface.

``Tap``          a ring buffer the audio callback writes into (no allocation; one writer, one reader).
``Spectrogram``  turns the latest samples of a tap into one column of log-frequency band levels per call to
                 ``push`` and keeps a scrolling history, drawn as characters or coloured cells.

The two spectrograms in the interface (what goes in, what comes out) share one fixed dB scale, so the same
colour means the same level on both and the pedal's effect can be compared by eye.  Levels are dBFS of a sine
of that amplitude (a full-scale sine reads 0 dB).
"""
import numpy as np

# Characters from quietest to loudest, for terminals without colour.
ASCII_RAMP = " .:-=+*#%@"


# Lock-free ring buffer: the audio thread writes, the UI thread reads.
class Tap:
    """Ring buffer of the most recent samples.  ``write`` runs in the audio callback, ``latest`` in the UI thread
    (a race can only mix two adjacent blocks in the picture, never crash)."""

    def __init__(self, n=16384):
        self.n = int(n)
        self.buf = np.zeros(self.n, dtype=np.float32)
        self.pos = 0                                      # total samples written so far

    # Keep only the newest n samples, wrapping around the end of the buffer.
    def write(self, x):
        x = x[-self.n:]
        m = len(x)
        i = self.pos % self.n
        k = min(m, self.n - i)
        self.buf[i:i + k] = x[:k]
        if k < m:
            self.buf[:m - k] = x[k:]
        self.pos += m

    # Read the newest `count` samples in chronological order (indices wrap with modulo).
    def latest(self, count):
        """The last ``count`` samples as a new float64 array (zeros before anything was written)."""
        count = min(int(count), self.n)
        end = self.pos
        idx = (np.arange(end - count, end) % self.n)
        out = self.buf[idx].astype(np.float64)
        if end < count:
            out[:count - end] = 0.0
        return out

    def clear(self):
        self.buf[:] = 0.0
        self.pos = 0


# BANDS log-spaced frequency bands; `hist` is a scrolling (time, band) array of dB levels.
class Spectrogram:
    BANDS = 64

    def __init__(self, sr, nfft=2048, fmin=60.0, fmax=16000.0, history=600, floor_db=-100.0, ceil_db=-10.0):
        self.sr, self.nfft = int(sr), int(nfft)
        self.floor_db, self.ceil_db = float(floor_db), float(ceil_db)
        # Hann window reduces spectral leakage; scale makes a sine of amplitude A show as A.
        # DIFFERS from pedalboard/: pedalboard/ sets window and scale after the band arrays (same values) and cites the coursework STFT.
        self.window = np.hanning(self.nfft)
        self.scale = 2.0 / self.window.sum()              # a sine of amplitude A gives a peak of A
        self.freqs = np.fft.rfftfreq(self.nfft, 1.0 / self.sr)
        fmax = min(float(fmax), 0.49 * self.sr)
        # Band edges spaced logarithmically, matching how pitch is heard.
        self.edges = np.geomspace(fmin, fmax, self.BANDS + 1)
        self.centers = np.sqrt(self.edges[:-1] * self.edges[1:])
        # Which FFT bins belong to each band.
        self.lo = np.searchsorted(self.freqs, self.edges[:-1])
        self.hi = np.searchsorted(self.freqs, self.edges[1:])
        self.hist = np.full((int(history), self.BANDS), self.floor_db)    # (time, band); newest at the end

    def reset(self):
        self.hist[:] = self.floor_db

    # One FFT of the newest samples -> a dB level per band (peak power in each band).
    def column(self, samples):
        """Band levels in dB (BANDS,) for the last ``nfft`` samples."""
        x = np.asarray(samples, dtype=np.float64)[-self.nfft:]
        if len(x) < self.nfft:
            x = np.concatenate([np.zeros(self.nfft - len(x)), x])
        mag = np.abs(np.fft.rfft(x * self.window)) * self.scale
        power = mag * mag
        # peak power in each band, so a sine of amplitude A reads as A; bands narrower than one FFT bin interpolate
        # DIFFERS from pedalboard/: pedalboard/ fills `peak` with a per-band loop; here a list comprehension plus one vectorised np.interp
        # for the bands narrower than one FFT bin. Same result.
        peak = np.array([power[l:h].max() if h > l else 0.0 for l, h in zip(self.lo, self.hi)])
        narrow = self.hi <= self.lo
        if narrow.any():
            peak[narrow] = np.interp(self.centers[narrow], self.freqs, power)
        mean = peak
        return 10.0 * np.log10(mean + 1e-12)

    # Scroll the history left and add the newest column on the right.
    def push(self, samples):
        self.hist[:-1] = self.hist[1:]
        self.hist[-1] = self.column(samples)

    # Resample the history to a screen grid (rows x cols) of integer levels; the loudest value in each cell wins.
    # DIFFERS from pedalboard/: pedalboard/ factors the band-grouping into a helper, _groups(rows), shared by grid() and row_freqs();
    # here each method computes its own edges.
    def grid(self, rows, cols, n_levels=16):
        """Integer levels (rows, cols) in 0..n_levels-1: row 0 = highest frequency, last column = newest."""
        cols = min(int(cols), len(self.hist))
        rows = max(int(rows), 1)
        h = self.hist[-cols:].T                           # (band, time)
        if cols < int(cols):                              # (never: cols already clipped)
            pass
        edges = np.linspace(0, self.BANDS, rows + 1).round().astype(int)
        edges[1:] = np.maximum(edges[1:], edges[:-1] + 1)
        edges = np.minimum(edges, self.BANDS)
        out = np.stack([h[a:max(b, a + 1)].max(axis=0) for a, b in zip(edges[:-1], edges[1:])])
        out = np.clip((out - self.floor_db) / (self.ceil_db - self.floor_db), 0.0, 1.0)
        return np.rint(out * (n_levels - 1)).astype(int)[::-1]

    # Frequency labels for the grid rows.
    def row_freqs(self, rows):
        """Centre frequency (Hz) of each row of ``grid(rows, ...)``, top (highest) first."""
        edges = np.linspace(0, self.BANDS, max(int(rows), 1) + 1).round().astype(int)
        mids = np.clip(((edges[:-1] + edges[1:]) // 2), 0, self.BANDS - 1)
        return self.centers[mids][::-1]


# Short label such as '250' or '4k'.
def freq_label(hz):
    return f"{hz / 1000:.0f}k" if hz >= 1000 else f"{hz:.0f}"


# Map levels to characters of ASCII_RAMP.
def ramp_text(levels, n_levels=16):
    """Plain-text rendering of a row of levels (used when the terminal has no colours)."""
    idx = (np.asarray(levels) * (len(ASCII_RAMP) - 1) + (n_levels - 1) // 2) // (n_levels - 1)
    return "".join(ASCII_RAMP[int(i)] for i in idx)


# Same analysis for a whole file (used by the web API for uploaded recordings).
def offline_spectrogram(x, sr, hop_s=0.1, nfft=2048):
    """Spectrogram of a whole recording, for the web API.  ``x`` is (n,) or (channels, n); channels are averaged.

    Returns ``{"times": [s], "freqs_hz": [Hz, ascending], "db": [[...]]}`` with ``db[band][frame]`` in whole dBFS,
    on the same scale as the terminal spectrograms (a full-scale sine reads 0).  Frame k is centred on times[k].
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0)
    sp = Spectrogram(sr, nfft=nfft)
    hop = max(int(round(hop_s * sr)), 1)
    # Pad so the first frame is centred on t=0 and the last frame is complete.
    pad = np.concatenate([np.zeros(nfft // 2), x, np.zeros(nfft)])
    starts = range(0, max(len(x), 1), hop)
    cols = np.stack([sp.column(pad[a:a + nfft]) for a in starts], axis=1)         # (band, frame)
    return {"times": [round((a) / sr, 3) for a in starts],
            "freqs_hz": [round(float(f), 1) for f in sp.centers],
            "db": np.rint(np.clip(cols, sp.floor_db, sp.ceil_db)).astype(int).tolist()}
