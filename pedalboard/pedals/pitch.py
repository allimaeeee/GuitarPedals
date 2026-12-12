"""Pitch shifter and octaver.

DSP: a **delay-line (Doppler) pitch shifter** -- dsp/modulation.py.  A read
tap whose delay grows by ``1 - ratio`` samples per sample plays the signal at
``ratio = 2**(semitones/12)`` times the speed; because the delay cannot grow
forever it is a sawtooth over a window of ``window_ms``, and two taps half a
window apart are cross-faded with sin^2/cos^2 so each tap's reset is inaudible.
Small windows track attacks better but flutter on low notes; large windows are
smoother but smear (the trade-off of every time-domain shifter).  Fractional
reads use Hermite interpolation.  Latency is about ``window_ms / 2``.

``PitchShifter``: one shifted voice + dry.  ``Octaver``: one octave down and one
octave up voice, each with its own level, plus dry.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.delayline import pow2_at_least
from ..dsp.modulation import pitch_shift_kernel

# Upper limit for the shifter window; sizes the delay buffer.
MAX_WINDOW_MS = 120.0


# Internal helper: one pitch-shifted 'voice' with its own delay buffer and sweep phase.
class _Shifter:
    """One shifter voice (own delay line + phase)."""

    def __init__(self, sr, channels):
        self.sr = sr
        # Buffer sized for the longest window (power of two for mask wrapping).
        self.buf = np.zeros((channels, pow2_at_least(int(MAX_WINDOW_MS * 1e-3 * sr) + 16)))
        self.reset()

    def reset(self):
        self.buf[:] = 0.0
        self.wpos = 0
        self.phase = np.zeros(1)

    # Convert the window from ms to samples, then let the kernel produce the shifted audio.
    def run(self, x, ratio, window_ms, y):
        W = window_ms * self.sr / 1000.0
        self.wpos = pitch_shift_kernel(x, self.buf, self.wpos, ratio, W, self.phase, y)
        return y


@register
# One shifted voice mixed with dry. mix=1 gives wet only.
class PitchShifter(Pedal):
    # semitones is smoothed (40 ms) so sweeping it glides rather than clicks; window_ms switches (cross-fades) because it changes the buffer geometry.
    def _setup(self):
        self.add("semitones", 12.0, min=-24.0, max=24.0, unit="st", smoothing_ms=40.0)
        self.add("mix", 1.0, min=0.0, max=1.0)
        self.add("window_ms", 50.0, min=15.0, max=MAX_WINDOW_MS, unit="ms", switch=True)

    def _prepare(self):
        self.voice = _Shifter(self.sr, self.nch)
        self._wet = np.zeros((self.nch, self.max_block))

    def _reset(self):
        self.voice.reset()

    # semitones -> speed ratio: each 12 semitones doubles the frequency.
    def _process(self, x, n):
        P = self.params
        ratio = np.power(2.0, P["semitones"].tick(n) / 12.0)
        wet = self.voice.run(x, ratio, P["window_ms"].value, self._wet[:, :n])
        mix = P["mix"].tick(n)
        out = self._out[:, :n]
        np.multiply(wet, mix, out=out)
        out += x * (1.0 - mix)
        return out


@register
# Two voices (one octave down = ratio 0.5, one up = ratio 2.0) plus the dry signal, each with its own level.
class Octaver(Pedal):
    def _setup(self):
        self.add("down", 0.7, min=0.0, max=1.0)
        self.add("up", 0.0, min=0.0, max=1.0)
        self.add("dry", 0.7, min=0.0, max=1.0)
        self.add("window_ms", 60.0, min=20.0, max=MAX_WINDOW_MS, unit="ms", switch=True)

    # Fixed ratios as 1-element arrays (the kernel broadcasts a length-1 array).
    def _prepare(self):
        self.vd, self.vu = _Shifter(self.sr, self.nch), _Shifter(self.sr, self.nch)
        self._wd = np.zeros((self.nch, self.max_block))
        self._wu = np.zeros((self.nch, self.max_block))
        self._r_down = np.full(1, 0.5)
        self._r_up = np.full(1, 2.0)

    def _reset(self):
        self.vd.reset()
        self.vu.reset()

    # Run both voices, then sum them with their level knobs.
    def _process(self, x, n):
        P = self.params
        W = P["window_ms"].value
        d = self.vd.run(x, self._r_down, W, self._wd[:, :n])
        u = self.vu.run(x, self._r_up, W, self._wu[:, :n])
        out = self._out[:, :n]
        np.multiply(d, P["down"].tick(n), out=out)
        out += u * P["up"].tick(n)
        out += x * P["dry"].tick(n)
        return out
