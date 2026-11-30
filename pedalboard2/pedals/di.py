"""Line-out / DI box: splits the signal to a second output.

The main path is passed through untouched; a copy (``level_db`` scaled) is
published as a *tap*: ``tap`` (the last block) and, when recording is on, a
growing ``recording()`` of everything tapped.  Put it first on the board for a
clean DI take (to re-amp later), or after the cab for a processed line-out.  The
real-time host sends taps to extra output channels.  (A fully bypassed DI box
stops tapping.)
"""
import numpy as np

from ..core import Pedal, register


@register
class DIBox(Pedal):
    def __init__(self, name=None, record=False, **params):
        self._rec_on = bool(record)
        super().__init__(name, **params)

    def config(self):
        return {"record": self._rec_on}

    def _setup(self):
        self.add("level_db", 0.0, min=-40.0, max=12.0, unit="dB")

    def _prepare(self):
        self._tapbuf = np.zeros((self.nch, self.max_block))
        self._tapn = 0

    def _reset(self):
        self._chunks = []
        self._tapn = 0

    @property
    def tap(self):
        return self._tapbuf[:, :self._tapn]

    def start_recording(self):
        self._chunks, self._rec_on = [], True

    def stop_recording(self):
        self._rec_on = False

    def recording(self):
        """Everything tapped since start_recording(): float32 (channels, N)."""
        if not self._chunks:
            return np.zeros((self.nch, 0), dtype=np.float32)
        return np.concatenate(self._chunks, axis=1)

    def _process(self, x, n):
        t = self._tapbuf[:, :n]
        np.multiply(x, np.power(10.0, self.params["level_db"].tick(n) * 0.05), out=t)
        self._tapn = n
        if self._rec_on:
            self._chunks.append(t.astype(np.float32))
        return x
