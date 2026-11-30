"""Wah / auto-wah.

DSP: a resonant **band-pass** (the SVF of dsp/svf.py) whose centre frequency
sweeps exponentially between ``freq_min`` and ``freq_max``:
``fc = fmin * (fmax/fmin)**pos``, ``pos`` in [0, 1].  Where ``pos`` comes from:

* ``manual``   -- the ``pedal`` parameter (the foot position), automatable;
* ``envelope`` -- a peak envelope follower on the input times ``sens``
  (auto-wah: harder picking opens the filter);
* ``lfo``      -- ``pedal + depth/2 * sin(2 pi phase)`` with the LFO rate set
  in Hz or **tempo-synced** (``sync="on"``: one cycle per ``division`` note at
  ``bpm``).  The LFO phase is a persistent accumulator, so blocks join without
  a phase jump.

Modelled on the Cry Baby style of inductor wah (centre ~350 Hz - 2.2 kHz).
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.envelope import follower_kernel, ms_to_coef
from ..dsp.svf import SVF
from ._sync import DIVISIONS, division_hz


@register
class Wah(Pedal):
    def _setup(self):
        self.add("mode", "manual", choices=["manual", "envelope", "lfo"])
        self.add("pedal", 0.5, min=0.0, max=1.0, smoothing_ms=15.0)
        self.add("freq_min", 350.0, min=100.0, max=2000.0, unit="Hz", log=True)
        self.add("freq_max", 2200.0, min=500.0, max=6000.0, unit="Hz", log=True)
        self.add("q", 5.0, min=0.7, max=20.0)
        self.add("sens", 6.0, min=0.0, max=40.0)
        self.add("env_attack_ms", 5.0, min=0.5, max=100.0, unit="ms")
        self.add("env_release_ms", 150.0, min=10.0, max=1500.0, unit="ms")
        self.add("lfo_rate", 1.5, min=0.05, max=15.0, unit="Hz", test_tol=3.0)  # rate change shifts LFO phase
        self.add("depth", 1.0, min=0.0, max=1.0)
        self.add("sync", "off", choices=["off", "on"])
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm")
        self.add("division", "1/4", choices=DIVISIONS)
        self.add("mix", 1.0, min=0.0, max=1.0)
        self.add("level_db", 0.0, min=-24.0, max=24.0, unit="dB")

    def _prepare(self):
        self.svf = SVF(self.sr, self.nch)
        self._env = np.empty(self.max_block)

    def _reset(self):
        self.svf.reset()
        self._st = np.zeros(1)
        self._phase = 0.0

    def _process(self, x, n):
        P = self.params
        mode = P["mode"].value
        pedal = P["pedal"].tick(n)
        if mode == "manual":
            pos = pedal
        elif mode == "envelope":
            e = self._env[:n]
            follower_kernel(x, ms_to_coef(P["env_attack_ms"].tick(n, True), self.sr),
                            ms_to_coef(P["env_release_ms"].tick(n, True), self.sr), self._st, e)
            pos = np.minimum(e * P["sens"].tick(n), 1.0)
        else:
            if P["sync"].value == "on":
                rate = division_hz(P["bpm"].tick(n), P["division"].value)
            else:
                rate = P["lfo_rate"].tick(n)
            ph = self._phase + np.cumsum(rate / self.sr)
            self._phase = float(ph[-1] % 1.0)
            pos = np.clip(pedal + 0.5 * P["depth"].tick(n) * np.sin(2 * np.pi * ph), 0.0, 1.0)
        fmin = P["freq_min"].tick(n)
        fmax = np.maximum(P["freq_max"].tick(n), fmin * 1.01)
        fc = fmin * np.power(fmax / fmin, pos)
        out = self._out[:, :n]
        self.svf.run(x, out, fc, P["q"].tick(n, True), "bandpass")
        mix = P["mix"].tick(n)
        out *= mix * np.power(10.0, P["level_db"].tick(n) * 0.05)
        out += x * (1.0 - mix)
        return out
