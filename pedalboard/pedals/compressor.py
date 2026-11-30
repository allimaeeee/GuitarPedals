"""Feed-forward compressor.

TODO(YOU): an RMS-based compressor (ch. 13).
  1. level detector: RMS (one-pole average of x^2, ~10 ms) or peak, on the channel-linked input -> level in dB
  2. static gain computer: above threshold_db the output level rises by 1/ratio dB per input dB; a soft knee of
     width knee_db rounds the corner (Giannoulis, Massberg & Reiss, JAES 2012)
  3. smooth the gain reduction (dB) with separate attack (reduction increasing) and release one-pole coefficients
  4. apply the gain, then makeup_db, and blend with the dry signal by `mix` (parallel compression)
Starting point: coursework/dynamics.py _compress_gain + bus_compress (soft-knee gain computer with attack/release).
It restarts its state on every call; a pedal must carry the smoother's state between blocks.
"""
import numpy as np

from ..core import Pedal, register
from ..dsp.envelope import ms_to_coef  # noqa: F401


@register
class Compressor(Pedal):
    def _setup(self):
        self.add("threshold_db", -20.0, min=-60.0, max=0.0, unit="dB")
        self.add("ratio", 4.0, min=1.0, max=20.0)
        self.add("attack_ms", 10.0, min=0.1, max=200.0, unit="ms")
        self.add("release_ms", 120.0, min=5.0, max=2000.0, unit="ms")
        self.add("knee_db", 6.0, min=0.0, max=24.0, unit="dB")
        self.add("makeup_db", 0.0, min=-12.0, max=36.0, unit="dB")
        self.add("mix", 1.0, min=0.0, max=1.0)
        self.add("detector", "rms", choices=["rms", "peak"])

    def _prepare(self):
        # TODO(YOU): allocate anything sized by self.nch / self.max_block
        raise NotImplementedError("TODO(YOU): Compressor._prepare")

    def _reset(self):
        # TODO(YOU): zero the state: mean-square (detector) and gain reduction
        raise NotImplementedError("TODO(YOU): Compressor._reset")

    def _process(self, x, n):
        # TODO(YOU): P = self.params; thr = P['threshold_db'].tick(n, True) ... then fill and return self._out[:, :n]
        raise NotImplementedError("TODO(YOU): Compressor._process")
