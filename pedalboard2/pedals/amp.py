"""Guitar amp simulator with a built-in speaker cabinet (``cab`` param).

Signal flow (each stage is one idea):

1. **Input gain** (0 .. 24 dB, smoothed).
2. **Tone stack**: bass (low shelf 120 Hz), mid (peak 600 Hz), treble (high
   shelf 3 kHz), each +-12 dB around the 0.5 knob position.  Three independent
   RBJ filters stand in for a passive Fender/Marshall stack (no interaction
   between knobs).
3. **Preamp**: two cascaded waveshaping stages, 2x oversampled.  Stage 1 is an
   asymmetric tanh (tube-like even harmonics), then a 90 Hz high-pass (coupling
   capacitor) and 8 kHz low-pass, then stage 2 is a tanh whose gain rises with
   ``gain``.  Low ``gain`` is clean, high ``gain`` is lead.
4. **Power amp sag / compression**: a peak envelope follower (10 ms attack,
   200 ms release) lowers the stage gain as ``1 / (1 + 1.5*sag*env)`` -- the
   supply voltage "sagging" under load -- then a second tanh (also 2x
   oversampled) models output-stage saturation.
5. **Presence**: a high shelf at 3.5 kHz (0 .. +8 dB) -- a feedback-loop control
   in real amps.
6. **Cabinet** (``cab`` = 4x12 / 2x12 / 1x12 / direct, or ``off``): a speaker
   impulse response synthesized from an EQ curve (dsp/ir_synth.py ``cab_ir``:
   low-end resonance, presence bump, roll-off above ~5 kHz), applied by
   zero-latency partitioned convolution.  Without it the amp sounds thin and
   fizzy through headphones.
7. **Master** volume (dB).
"""
from functools import lru_cache

import numpy as np

from ..core import Pedal, register
from ..dsp.biquad import BiquadChain
from ..dsp.fft_conv import PartitionedConvolver
from ..dsp.ir_synth import CAB_VOICINGS, cab_ir
from ..dsp.envelope import follower_kernel, ms_to_coef
from ..dsp.oversample import Oversampler2x
from ..dsp.shapers import asym_tanh


@lru_cache(maxsize=32)
# Cabinet IRs are expensive to synthesise, so cache them by (sample rate, voicing, brightness). Length scales with the sample rate.
def _cab(sr, voicing, brightness):
    return cab_ir(sr, voicing, int(round(2048 * sr / 44100)), brightness)


@register
# DIFFERS from pedalboard/: identical code; only the module docstring wording differs.
class Amp(Pedal):
    # All knobs are 0..1 except master_db; cab is a choice and cross-fades when changed.
    def _setup(self):
        self.add("gain", 0.4, min=0.0, max=1.0)
        self.add("bass", 0.5, min=0.0, max=1.0)
        self.add("mid", 0.5, min=0.0, max=1.0)
        self.add("treble", 0.5, min=0.0, max=1.0)
        self.add("presence", 0.4, min=0.0, max=1.0)
        self.add("sag", 0.3, min=0.0, max=1.0)
        self.add("master_db", -6.0, min=-40.0, max=12.0, unit="dB")
        self.add("cab", "4x12", choices=["off"] + list(CAB_VOICINGS))

    # Build the cabinet convolver ('off' skips it).
    def _build_cab(self):
        v = self.params["cab"].value
        self.conv = None if v == "off" else PartitionedConvolver(_cab(self.sr, v, 0.0), self.nch, P=128)

    # Changing the cab voicing needs a new impulse response.
    def _on_switch(self, name):
        self._build_cab()

    # Allocate each stage: tone stack, inter-stage filters (at 2x sr), DC blocker, presence shelf, two oversamplers (preamp and power amp), envelope coefficients.
    def _prepare(self):
        C, sr = self.nch, self.sr
        self.stack = BiquadChain(["lowshelf", "peaking", "highshelf"], sr, C)
        self.inter = BiquadChain(["highpass", "lowpass"], 2 * sr, C)
        self.dc = BiquadChain(["highpass"], sr, C)
        self.pres = BiquadChain(["highshelf"], sr, C)
        self.os1, self.os2 = Oversampler2x(C), Oversampler2x(C)
        self._build_cab()
        self._wet = np.zeros((self.nch, self.max_block))
        self._env = np.empty(self.max_block)
        self._att = ms_to_coef(10.0, sr)[None]
        self._rel = ms_to_coef(200.0, sr)[None]

    # Clear filter / oversampler / envelope / convolver state.
    def _reset(self):
        for o in (self.stack, self.inter, self.dc, self.pres, self.os1, self.os2):
            o.reset()
        self._st = np.zeros(1)
        if self.conv is not None:
            self.conv.reset()

    # 1. Input gain (up to 24 dB).
    def _process(self, x, n):
        P = self.params
        y = self._out[:, :n]
        gain = P["gain"].tick(n)
        np.multiply(x, np.power(10.0, gain * 24.0 / 20.0 * 0.5), out=y)
        # 2. Tone stack: each knob maps 0..1 to -12..+12 dB around its centre frequency.
        db = [(P[k].tick(n, True) - 0.5) * 24.0 for k in ("bass", "mid", "treble")]
        self.stack.run(y, y, [120.0, 600.0, 3000.0], [0.7, 0.7, 0.7], db)
        # 3. Preamp: stage 1 = asymmetric tanh.
        # preamp (oversampled)
        g1 = 1.0 + 6.0 * gain
        y *= g1
        u = self.os1.up(y)
        u = asym_tanh(u, 1.25)
        # Coupling-cap high-pass and treble roll-off between stages.
        self.inter.run(u, u, [90.0, 8000.0], 0.7071)
        # Stage 2 gain rises with the gain knob (repeat: gain array is at the base rate, u is at 2x).
        u *= np.repeat(1.0 + 5.0 * gain, 2)
        u = np.tanh(u)
        y[:] = self.os1.down(u)
        # Remove the DC offset created by the asymmetric stage.
        self.dc.run(y, y, 20.0, 0.7071)
        # 4. Power amp: the envelope follower measures loudness; louder = lower gain (supply sag).
        # power amp: sag then saturation
        env = self._env[:n]
        follower_kernel(y, self._att, self._rel, self._st, env)
        sag = 1.0 / (1.0 + 1.5 * P["sag"].tick(n) * env)
        y *= sag
        # Output-stage saturation, again oversampled.
        u = self.os2.up(y)
        u = np.tanh(1.5 * u) / 1.5
        y[:] = self.os2.down(u)
        # 5. Presence: high-shelf boost up to +8 dB.
        self.pres.run(y, y, 3500.0, 0.7071, P["presence"].tick(n, True) * 8.0)
        # 6. Speaker cabinet via convolution, then 7. master volume.
        if self.conv is not None:
            y[:] = self.conv.process(y, self._wet[:, :n])
        y *= np.power(10.0, P["master_db"].tick(n) * 0.05)
        return y
