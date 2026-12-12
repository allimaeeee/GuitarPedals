"""Chromatic tuner (YIN pitch detection).

DSP: every ``hop`` samples the last ~93 ms of the (mono-summed) input is analysed
with the **YIN** algorithm (de Cheveigne & Kawahara, JASA 2002):

1. difference function ``d(tau) = sum_j (x[j] - x[j+tau])^2``, computed with an FFT
   cross-correlation (``d = e1 + e2(tau) - 2 r(tau)``);
2. cumulative-mean normalisation ``d'(tau) = d(tau) * tau / sum_{k<=tau} d(k)``,
   which removes the bias towards small lags (octave-too-high errors);
3. the first lag where ``d'`` dips under an absolute threshold (then followed
   to its local minimum), with **parabolic interpolation** for sub-sample lag.

``f0 = sr / tau``; ``cents = 1200*log2(f0 / nearest note)`` relative to
``ref_hz`` (A4).  The result is stored in ``frequency``, ``note``, ``cents``,
``confidence`` (readable from any thread).  The audio passes through unchanged,
or is muted with ``mute`` (smoothed to avoid clicks).  Detection runs inline once
per hop (~0.3 ms); it does not depend on the block size.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import pow2_at_least

# Note names for pitch classes 0..11, starting at C.
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


# YIN pitch detector. Returns (frequency, confidence) or (0, 0) if nothing clear is found.
def yin(frame, sr, fmin=50.0, fmax=1200.0, threshold=0.15):
    """-> (frequency Hz or 0.0, confidence in [0, 1])."""
    x = np.asarray(frame, dtype=np.float64)
    n = len(x)
    # Search lags from the lowest to the highest expected pitch (fmin..fmax).
    tau_max = min(int(sr / fmin), n // 2 - 1)
    tau_min = max(int(sr / fmax), 2)
    W = n - tau_max
    L = pow2_at_least(n + W)
    # Cross-correlation by FFT (fast), used inside the difference function.
    r = np.fft.irfft(np.conj(np.fft.rfft(x[:W], L)) * np.fft.rfft(x, L), L)[:tau_max + 1]
    # Running sums of x^2 give the two energy terms for every lag cheaply.
    cs = np.concatenate(([0.0], np.cumsum(x * x)))
    e1 = cs[W]
    taus = np.arange(tau_max + 1)
    e2 = cs[taus + W] - cs[taus]
    # Difference function: small where the signal repeats itself after tau samples.
    d = e1 + e2 - 2.0 * r
    d[0] = 0.0
    # Cumulative-mean normalisation: stops tiny lags from always looking best.
    cm = np.ones(tau_max + 1)
    run = np.cumsum(d[1:])
    cm[1:] = d[1:] * taus[1:] / np.maximum(run, 1e-20)
    # Take the first dip below the threshold, then walk to the bottom of that dip.
    tau = 0
    for t in range(tau_min, tau_max):
        if cm[t] < threshold:
            while t + 1 < tau_max and cm[t + 1] < cm[t]:
                t += 1
            tau = t
            break
    # No dip under the threshold: fall back to the global minimum, but reject if it is not convincing.
    if tau == 0:
        t = tau_min + int(np.argmin(cm[tau_min:tau_max]))
        if cm[t] > 0.35:
            return 0.0, 0.0
        tau = t
    # Parabola through three points around the minimum gives sub-sample accuracy.
    a, b, c = cm[tau - 1], cm[tau], cm[tau + 1]
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
    return sr / (tau + shift), float(np.clip(1.0 - cm[tau], 0.0, 1.0))


# Frequency -> MIDI note number (A4 = 69); the nearest note and the cents (1/100 semitone) offset.
def freq_to_note(f, ref=440.0):
    """-> (name like 'E2', cents -50..50)."""
    midi = 69.0 + 12.0 * np.log2(f / ref)
    near = int(np.round(midi))
    return f"{NOTE_NAMES[near % 12]}{near // 12 - 1}", float(100.0 * (midi - near))


@register
class Tuner(Pedal):
    # mute silences the output while tuning; threshold_db is the quietest signal that will be analysed.
    def _setup(self):
        self.add("mute", 0.0, min=0.0, max=1.0, smoothing_ms=10.0)
        self.add("ref_hz", 440.0, min=400.0, max=480.0, unit="Hz", smoothing_ms=0.0)
        self.add("threshold_db", -50.0, min=-80.0, max=-10.0, unit="dB", smoothing_ms=0.0)

    # Analysis window ~ 4.5 periods of 50 Hz (the lowest note we care about), updated every quarter window.
    def _prepare(self):
        self.N = pow2_at_least(int(self.sr / 50.0 * 4.5))
        self.hop = max(self.N // 4, 256)

    # hist = rolling buffer of recent mono samples; the last result is kept in plain attributes.
    def _reset(self):
        self.hist = np.zeros(self.N)
        self.count = 0
        self.since = 0
        self.frequency, self.note, self.cents, self.confidence = 0.0, "", 0.0, 0.0

    # Latest reading; safe to call from the UI thread.
    def info(self):
        return {"frequency": self.frequency, "note": self.note, "cents": self.cents, "confidence": self.confidence}

    # Skip until the buffer is full, and skip silence (RMS below threshold).
    def _detect(self):
        if self.count < self.N:
            return
        rms = np.sqrt(np.mean(self.hist[-self.N // 2:] ** 2))
        if 20 * np.log10(rms + 1e-12) < self.params["threshold_db"].value:
            self.frequency, self.note, self.cents, self.confidence = 0.0, "", 0.0, 0.0
            return
        f, conf = yin(self.hist, self.sr)
        if f > 0:
            self.frequency, self.confidence = f, conf
            self.note, self.cents = freq_to_note(f, self.params["ref_hz"].value)
        else:
            self.frequency, self.note, self.cents, self.confidence = 0.0, "", 0.0, 0.0

    # Collect samples into the rolling window, running detection every `hop` samples regardless of block size.
    def _process(self, x, n):
        mono = x.mean(axis=0)
        done = 0
        while done < n:
            c = min(n - done, self.hop - self.since)
            seg = mono[done:done + c]
            self.hist = np.concatenate((self.hist[c:], seg)) if c < self.N else seg[-self.N:].copy()
            self.count += c
            self.since += c
            done += c
            if self.since >= self.hop:
                self.since = 0
                self._detect()
        # Audio passes through (muted by the smoothed mute param).
        out = self._out[:, :n]
        np.multiply(x, 1.0 - self.params["mute"].tick(n), out=out)
        return out
