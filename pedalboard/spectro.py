"""Live spectrogram helpers: what goes in vs what comes out, for the terminal interface and the web API.

Plan: the audio callback writes the input and the output into two ``Tap`` ring buffers; every 50 ms the interface
takes the latest ``nfft`` samples of each, makes one column of log-frequency band levels (``Spectrogram.column``),
scrolls it into a history (``push``) and turns the history into a small grid of levels to draw (``grid``).  Both
spectrograms use the same fixed dB scale, so the same colour means the same level on the input and the output and
the pedal's effect can be compared by eye.  Levels are dBFS of a sine of that amplitude (a full-scale sine reads 0).

The spectrum is the STFT from the coursework (coursework/grains_stft.py, coursework/dft_spectrum.py): window the
last ``nfft`` samples with a Hann window, rfft, magnitude -> power -> peak power in each log-spaced band.
"""
import numpy as np

ASCII_RAMP = " .:-=+*#%@"


class Tap:
    """Ring buffer of the most recent samples.  ``write`` runs in the audio callback, ``latest`` in the UI thread
    (a race can only mix two adjacent blocks in the picture, never crash).  [AI] plumbing, as agreed in the proposal."""

    def __init__(self, n=16384):
        self.n = int(n)
        self.buf = np.zeros(self.n, dtype=np.float32)
        self.pos = 0                                      # total samples written so far

    def write(self, x):
        x = x[-self.n:]
        m = len(x)
        i = self.pos % self.n
        k = min(m, self.n - i)
        self.buf[i:i + k] = x[:k]
        if k < m:
            self.buf[:m - k] = x[k:]
        self.pos += m

    def latest(self, count):
        """The last ``count`` samples as a new float64 array (zeros before anything was written)."""
        count = min(int(count), self.n)
        end = self.pos
        idx = np.arange(end - count, end) % self.n
        out = self.buf[idx].astype(np.float64)
        if end < count:
            out[:count - end] = 0.0
        return out

    def clear(self):
        self.buf[:] = 0.0
        self.pos = 0


class Spectrogram:
    BANDS = 64

    def __init__(self, sr, nfft=2048, fmin=60.0, fmax=16000.0, history=600, floor_db=-100.0, ceil_db=-10.0):
        self.sr, self.nfft = int(sr), int(nfft)
        self.floor_db, self.ceil_db = float(floor_db), float(ceil_db)
        self.freqs = np.fft.rfftfreq(self.nfft, 1.0 / self.sr)                  # frequency of each rfft bin
        fmax = min(float(fmax), 0.49 * self.sr)
        self.edges = np.geomspace(fmin, fmax, self.BANDS + 1)                   # log-spaced band edges (Hz)
        self.centers = np.sqrt(self.edges[:-1] * self.edges[1:])               # band centres (Hz)
        self.lo = np.searchsorted(self.freqs, self.edges[:-1])                 # first rfft bin of each band
        self.hi = np.searchsorted(self.freqs, self.edges[1:])                  # one past the last bin of each band
        self.hist = np.full((int(history), self.BANDS), self.floor_db)         # (time, band); newest row at the end
        # DIFFERS from pedalboard2/: pedalboard2 sets window and scale before the band arrays (same values).
        self.window = np.hanning(self.nfft)                                    # Hann window (as in the coursework)
        self.scale = 2.0 / self.window.sum()                                   # a sine of amplitude A peaks at A

    def reset(self):
        self.hist[:] = self.floor_db

    def column(self, samples):
        """Band levels in dB, shape (BANDS,), for the last ``nfft`` samples (zero-padded at the front if fewer)."""
        x = np.asarray(samples, dtype=np.float64)[-self.nfft:]
        if len(x) < self.nfft:
            x = np.concatenate([np.zeros(self.nfft - len(x)), x])
        mag = np.abs(np.fft.rfft(x * self.window)) * self.scale        # windowed spectrum, scaled to amplitude
        power = mag * mag
        # DIFFERS from pedalboard2/: pedalboard2 uses a list comprehension plus one vectorised np.interp for narrow bands. Same result.
        peak = np.zeros(self.BANDS)
        for b in range(self.BANDS):
            if self.hi[b] > self.lo[b]:
                peak[b] = power[self.lo[b]:self.hi[b]].max()           # peak, so a sine of amplitude A reads as A
            else:                                                      # band narrower than one rfft bin
                peak[b] = np.interp(self.centers[b], self.freqs, power)
        return 10.0 * np.log10(peak + 1e-12)

    def push(self, samples):
        """Scroll the history one step (drop the oldest row) and append the new column."""
        self.hist[:-1] = self.hist[1:]
        self.hist[-1] = self.column(samples)

    # DIFFERS from pedalboard2/: pedalboard2 has no _groups helper: grid() and row_freqs() each compute the band edges themselves.
    def _groups(self, rows):
        """Band index boundaries for ``rows`` groups of bands (each group has at least one band)."""
        rows = max(int(rows), 1)
        edges = np.linspace(0, self.BANDS, rows + 1).round().astype(int)
        edges[1:] = np.maximum(edges[1:], edges[:-1] + 1)
        return np.minimum(edges, self.BANDS)

    def grid(self, rows, cols, n_levels=16):
        """Integer levels (rows, cols) in 0..n_levels-1: row 0 = highest frequency, last column = newest."""
        cols = min(int(cols), len(self.hist))
        h = self.hist[-cols:].T                                        # (band, time)
        edges = self._groups(rows)
        out = np.stack([h[a:max(b, a + 1)].max(axis=0) for a, b in zip(edges[:-1], edges[1:])])
        out = np.clip((out - self.floor_db) / (self.ceil_db - self.floor_db), 0.0, 1.0)   # floor..ceil -> 0..1
        return np.rint(out * (n_levels - 1)).astype(int)[::-1]         # flip so the highest frequency is row 0

    def row_freqs(self, rows):
        """Centre frequency (Hz) of each row of ``grid(rows, ...)``, highest first."""
        edges = self._groups(rows)
        mids = np.clip((edges[:-1] + edges[1:]) // 2, 0, self.BANDS - 1)
        return self.centers[mids][::-1]


def freq_label(hz):
    return f"{hz / 1000:.0f}k" if hz >= 1000 else f"{hz:.0f}"


def ramp_text(levels, n_levels=16):
    """Plain-text rendering of a row of levels (used when the terminal has no colours)."""
    idx = (np.asarray(levels) * (len(ASCII_RAMP) - 1) + (n_levels - 1) // 2) // (n_levels - 1)
    return "".join(ASCII_RAMP[int(i)] for i in idx)


def offline_spectrogram(x, sr, hop_s=0.1, nfft=2048):
    """Spectrogram of a whole recording, for the web API.  ``x`` is (n,) or (channels, n); channels are averaged.

    Returns ``{"times": [s], "freqs_hz": [Hz, ascending], "db": [[...]]}`` with ``db[band][frame]`` in whole dBFS,
    on the same scale as the terminal spectrograms (a full-scale sine reads 0).  Frame k is centred on times[k].
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 2:
        x = x.mean(axis=0)                                             # average the channels
    sp = Spectrogram(sr, nfft=nfft)
    hop = max(int(round(hop_s * sr)), 1)
    pad = np.concatenate([np.zeros(nfft // 2), x, np.zeros(nfft)])     # so frame k is centred on sample k * hop
    starts = range(0, max(len(x), 1), hop)
    cols = np.stack([sp.column(pad[a:a + nfft]) for a in starts], axis=1)   # (band, frame)
    return {"times": [round(a / sr, 3) for a in starts],
            "freqs_hz": [round(float(f), 1) for f in sp.centers],
            "db": np.rint(np.clip(cols, sp.floor_db, sp.ceil_db)).astype(int).tolist()}
