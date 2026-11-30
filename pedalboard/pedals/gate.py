"""Noise gate.

TODO(YOU): the envelope logic (ch. 13).  Mutes the signal when it falls below a threshold, with smooth
opening and closing so the gate does not click.

Suggested steps (per sample, state kept in arrays so output does not depend on the block size):
  1. envelope follower on |x| (channel-linked), or a running RMS
  2. compare the level in dB to threshold_db -> target gain 1 (open) or the range_db floor (closed);
     optional: hysteresis (close only below threshold - hysteresis_db) and a hold time before closing
  3. smooth the gain with one-pole attack/release (dsp.envelope.ms_to_coef gives the coefficient from ms)
  4. y = x * gain
A Python loop is fine first; add @jit from ..dsp._jit once it is correct.
Starting point: coursework/dynamics.py _compress_gain (attack/release coefficient exp(-1/(t*fs)), chosen by
whether the target is above the previous value).  Carry `prev` between blocks and use self.sr.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.envelope import ms_to_coef  # noqa: F401  (one-pole coefficient from milliseconds)


@register
class NoiseGate(Pedal):
    def _setup(self):
        self.add("threshold_db", -50.0, min=-90.0, max=0.0, unit="dB")
        self.add("hysteresis_db", 4.0, min=0.0, max=24.0, unit="dB")
        self.add("attack_ms", 1.0, min=0.05, max=100.0, unit="ms")
        self.add("hold_ms", 50.0, min=0.0, max=1000.0, unit="ms")
        self.add("release_ms", 100.0, min=1.0, max=2000.0, unit="ms")
        self.add("range_db", -80.0, min=-96.0, max=0.0, unit="dB")

    def _prepare(self):
        # TODO(YOU): allocate anything sized by self.nch / self.max_block
        raise NotImplementedError("TODO(YOU): NoiseGate._prepare")

    def _reset(self):
        # TODO(YOU): zero the state: envelope, gain, open/closed flag, hold counter
        raise NotImplementedError("TODO(YOU): NoiseGate._reset")

    def _process(self, x, n):
        # TODO(YOU): P = self.params; thr = P['threshold_db'].tick(n, True) ... then fill and return self._out[:, :n]
        raise NotImplementedError("TODO(YOU): NoiseGate._process")
