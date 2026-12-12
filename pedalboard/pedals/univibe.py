"""Uni-Vibe-style phase shifter.

DSP: like the phaser, a cascade of all-pass stages swept by an LFO, but with
the three things that make the Univibe sound different:

1. **Four stages with uneven frequencies** (ratios 0.55 : 0.9 : 1.45 : 2.4 of a
   common sweep), like the four photocell-loaded RC stages of the original,
   instead of identical stages -> notches that are not harmonically spaced.
2. A **lamp-like LFO**: the sine is squared (a bulb's brightness is nonlinear in
   drive) and passed through an asymmetric one-pole smoother with a fast rise and
   a slower fall (filament thermal inertia), so the sweep is skewed and soft.
3. ``mode``: *chorus* (wet + dry, notches) or *vibrato* (wet only, phase wobble).
Inspired by the Shin-ei/Dunlop Uni-Vibe; no circuit or code copied.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.envelope import ms_to_coef, asym_smooth_kernel
from ..dsp.modulation import allpass_cascade_kernel, allpass_coeff
from ._lfo import LFO, rate_from_params
from ._sync import DIVISIONS

# Each of the 4 stages sweeps at a different multiple of the common frequency (uneven spacing is the Uni-Vibe's character).
RATIOS = np.array([0.55, 0.9, 1.45, 2.4])


@register
class Univibe(Pedal):
    # mode: 'chorus' mixes in dry signal (notches), 'vibrato' is wet only (pitch wobble). intensity = sweep depth.
    def _setup(self):
        self.add("mode", "chorus", choices=["chorus", "vibrato"])
        self.add("rate", 0.9, min=0.05, max=10.0, unit="Hz")
        self.add("intensity", 0.8, min=0.0, max=1.0)
        self.add("freq_min", 250.0, min=50.0, max=2000.0, unit="Hz", log=True)
        self.add("freq_max", 2500.0, min=500.0, max=8000.0, unit="Hz", log=True)
        self.add("feedback", 0.25, min=-0.9, max=0.9)
        self.add("volume_db", 0.0, min=-24.0, max=12.0, unit="dB")
        self.add("sync", "off", choices=["off", "on"])
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm")
        self.add("division", "1/2", choices=DIVISIONS)

    # The lamp rises faster (18 ms) than it falls (60 ms).
    def _prepare(self):
        self.lfo = LFO()
        self._A = np.zeros((4, self.max_block))
        self._lamp = np.zeros(self.max_block)
        self._rise = float(ms_to_coef(18.0, self.sr))
        self._fall = float(ms_to_coef(60.0, self.sr))

    # z has room for 8 stages (only 4 used) to match the cascade kernel's layout.
    def _reset(self):
        self.lfo.reset()
        self.z = np.zeros((self.nch, 8))
        self.last = np.zeros(self.nch)
        self._lst = np.zeros(1)

    # LFO sine, squared: a bulb's brightness is not linear in its drive.
    def _process(self, x, n):
        P = self.params
        ph = self.lfo.advance(rate_from_params(P, n), self.sr)
        drive = (0.5 + 0.5 * np.sin(2 * np.pi * ph)) ** 2           # bulb brightness vs drive
        lamp = self._lamp[:n]
        # Lamp inertia: asymmetric smoothing skews and softens the sweep.
        asym_smooth_kernel(drive, self._rise, self._fall, self._lst, lamp)
        # Sweep position; the 0.35 offset roughly centres the lamp signal's average value.
        pos = np.clip(0.5 + P["intensity"].tick(n) * (lamp - 0.35), 0.0, 1.0)
        fmin = P["freq_min"].tick(n)
        fmax = np.maximum(P["freq_max"].tick(n), fmin * 1.01)
        # Exponential sweep between fmin and fmax.
        f = fmin * np.power(fmax / fmin, pos)
        A = self._A[:, :n]
        # Each stage gets the common frequency times its own ratio.
        for s in range(4):
            A[s] = allpass_coeff(f * RATIOS[s], self.sr)
        out = self._out[:, :n]
        # Four all-pass stages in series with a little feedback.
        allpass_cascade_kernel(x, A, 4, P["feedback"].tick(n, True), self.z, self.last, out)
        # Chorus mode: average wet and dry (the 0.5 keeps the level steady); vibrato mode keeps wet only.
        if P["mode"].value == "chorus":
            out += x
            out *= 0.5
        out *= np.power(10.0, P["volume_db"].tick(n) * 0.05)
        return out
