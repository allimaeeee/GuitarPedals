"""Live spectrogram helpers: what goes in vs what comes out, for the terminal interface and the web API.

Plan: the audio callback writes the input and the output into two ``Tap`` ring buffers; every 50 ms the interface
takes the latest ``nfft`` samples of each, makes one column of log-frequency band levels (``Spectrogram.column``),
scrolls it into a history (``push``) and turns the history into a small grid of levels to draw (``grid``).  Both
spectrograms use the same fixed dB scale, so the same colour means the same level on the input and the output and
the pedal's effect can be compared by eye.  Levels are dBFS of a sine of that amplitude (a full-scale sine reads 0).

Provided (plumbing): ``Tap``, the constants, ``freq_label``, ``ramp_text`` and ``Spectrogram.__init__``.
TODO(YOU): the spectrum itself -- ``column``, ``push``, ``grid``, ``row_freqs`` and ``offline_spectrogram`` --
which is the STFT from my earlier coursework:
  coursework/grains_stft.py   hann_window, task1_extract_frames (frames of nfft at a hop), task5_stft
                              (frame * Hann -> rfft -> magnitude)
  coursework/dft_spectrum.py  task1_dft / task2_hann_window (Assignment 6), centroid (Assignment 5: windowed rfft ->
                              power spectrum -> weighted by frequency)
Reference implementation, to read after my own attempt: pedalboard2/spectro.py.
Tests (they skip until the pieces exist): tests/test_spectro.py.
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
        # TODO(YOU): the analysis window (Hann, length nfft) and the scale factor that makes a sine of amplitude A
        # read as A.  e.g. self.window = ..., self.scale = 2 / self.window.sum()

    def reset(self):
        self.hist[:] = self.floor_db

    def column(self, samples):
        """TODO(YOU): band levels in dB, shape (BANDS,), for the last ``nfft`` samples (zero-pad at the front if fewer).

        Steps: window the samples -> rfft -> magnitude * scale -> power = magnitude**2 -> for each band take the
        PEAK power over rfft bins self.lo[b]:self.hi[b] (a sine of amplitude A then reads as A; the mean over the
        band would read too low) -> 10*log10(power + 1e-12).  Bands narrower than one rfft bin (lo == hi, at the
        low end) have no bin of their own: use np.interp(self.centers[b], self.freqs, power).
        Starting point: coursework/grains_stft.py task5_stft, coursework/dft_spectrum.py centroid.
        """
        raise NotImplementedError("TODO(YOU): Spectrogram.column")

    def push(self, samples):
        """TODO(YOU): scroll the history one step (drop the oldest row) and append ``column(samples)`` as the newest."""
        raise NotImplementedError("TODO(YOU): Spectrogram.push")

    def grid(self, rows, cols, n_levels=16):
        """TODO(YOU): integer levels, shape (rows, cols), each in 0..n_levels-1; row 0 = HIGHEST frequency and the
        last column = newest.  Take the last ``cols`` history rows (at most len(self.hist)), group the BANDS bands
        into ``rows`` groups (take the max within a group), then map floor_db..ceil_db linearly onto 0..n_levels-1
        (clip outside)."""
        raise NotImplementedError("TODO(YOU): Spectrogram.grid")

    def row_freqs(self, rows):
        """TODO(YOU): the centre frequency (Hz) of each row of ``grid(rows, ...)``, highest first (same grouping)."""
        raise NotImplementedError("TODO(YOU): Spectrogram.row_freqs")


def freq_label(hz):
    return f"{hz / 1000:.0f}k" if hz >= 1000 else f"{hz:.0f}"


def ramp_text(levels, n_levels=16):
    """Plain-text rendering of a row of levels (used when the terminal has no colours)."""
    idx = (np.asarray(levels) * (len(ASCII_RAMP) - 1) + (n_levels - 1) // 2) // (n_levels - 1)
    return "".join(ASCII_RAMP[int(i)] for i in idx)


def offline_spectrogram(x, sr, hop_s=0.1, nfft=2048):
    """TODO(YOU): spectrogram of a whole recording, for the web API.  ``x`` is (n,) or (channels, n); average the
    channels first.  Return ``{"times": [s], "freqs_hz": [Hz, ascending], "db": [[...]]}`` with ``db[band][frame]``
    in whole dBFS (np.rint, clipped to the scale), frame k centred on times[k].

    Steps: build a Spectrogram; pad the signal with nfft/2 zeros at the front and nfft at the end; for each hop
    (hop_s * sr samples) call ``column`` on the next nfft samples; stack the columns as (band, frame).
    Starting point: coursework/grains_stft.py task1_extract_frames and task5_stft (frames at a hop)."""
    raise NotImplementedError("TODO(YOU): offline_spectrogram")
