"""Looper: record / overdub / play, quantised to the tempo.

DSP/logic: a state machine over a pre-allocated ring of ``max_seconds`` of audio.

* ``state`` param (``stop``, ``record``, ``overdub``, ``play``, ``clear``) is the
  foot-switch.  Changes apply on the exact sample (render() splits blocks at
  events) and need no cross-fade because the loop itself is the signal.
* **Recording** writes the input into the buffer.  Leaving record (``play``)
  fixes the loop length.  With ``quantize`` = ``beat`` or ``bar`` the start of
  recording waits for the next transport boundary and the end waits until the
  recorded length is a whole number of beats/bars, so the loop length is always
  an exact multiple of the tempo grid (``bpm``, ``beats_per_bar``).  The
  transport is a sample counter, so this is deterministic and block-size
  independent.
* **Playing** adds ``level * loop`` to the dry input and wraps at the loop length.
* **Overdub** plays the loop and writes ``feedback * loop + input`` back into it
  (feedback < 1 fades older layers).
* The loop's first and last 2 ms are faded when recording ends, so the seam where
  the end meets the start is click-free even if the length is not a whole number of cycles.
"""
import numpy as np

from ..core import Pedal, register


@register
class Looper(Pedal):
    def __init__(self, name=None, max_seconds=20.0, **params):
        self.max_seconds = float(max_seconds)
        super().__init__(name, **params)

    def config(self):
        return {"max_seconds": self.max_seconds}

    def _setup(self):
        self.add("state", "stop", choices=["stop", "record", "overdub", "play", "clear"], switch=False)
        self.add("level", 1.0, min=0.0, max=1.5)
        self.add("feedback", 1.0, min=0.0, max=1.0)
        self.add("quantize", "off", choices=["off", "beat", "bar"], switch=False)
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm", smoothing_ms=0.0)
        self.add("beats_per_bar", 4.0, min=1.0, max=16.0, smoothing_ms=0.0)

    def _prepare(self):
        self.Lmax = int(self.max_seconds * self.sr)
        self.buf = np.zeros((self.nch, self.Lmax))

    def _reset(self):
        self.buf[:] = 0.0
        self.mode = "idle"        # idle, armed, recording, finishing, armed_play, playing, overdubbing, stopped
        self.length = 0
        self.rec_len = 0
        self.pos = 0
        self._t = 0               # transport (samples since reset)
        self._applied = self.params["state"].value
        self._then_overdub = False

    # ---- state machine ------------------------------------------------------
    def _quantum(self):
        q = self.params["quantize"].value
        if q == "off":
            return 0
        beat = 60.0 / self.params["bpm"].value * self.sr
        return max(int(round(beat * (self.params["beats_per_bar"].value if q == "bar" else 1.0))), 1)

    def _begin_record(self):
        self.buf[:] = 0.0
        self.length = self.rec_len = self.pos = 0
        self.mode = "recording"

    def _finish(self):
        self.length = max(self.rec_len, 1)
        f = min(int(0.002 * self.sr), self.length // 2)   # 2 ms fade in/out: the loop seam never clicks
        if f > 1:
            r = np.linspace(0.0, 1.0, f, endpoint=False)
            self.buf[:, :f] *= r
            self.buf[:, self.length - f:self.length] *= r[::-1]
        self.pos = 0
        self.mode = "overdubbing" if self._then_overdub else "playing"
        self._then_overdub = False

    def _request(self, cmd):
        m, q = self.mode, self._quantum()
        if cmd == "clear":
            self.buf[:] = 0.0
            self.mode, self.length, self.rec_len, self.pos = "idle", 0, 0, 0
            self.params["state"].value = self._applied = "stop"
            return
        if cmd == "record":
            if q == 0 or self._t % q == 0:
                self._begin_record()
            else:
                self.mode = "armed"
        elif cmd in ("play", "overdub"):
            self._then_overdub = cmd == "overdub"
            if m == "recording":
                if q == 0 or (self.rec_len > 0 and self.rec_len % q == 0):
                    self._finish()
                else:
                    self.mode = "finishing"
            elif m in ("playing", "overdubbing"):
                self.mode = "overdubbing" if cmd == "overdub" else "playing"
                self._then_overdub = False
            elif self.length > 0:
                self.pos = 0
                self.mode = "armed_play" if (q and self._t % q) else ("overdubbing" if cmd == "overdub" else "playing")
                if self.mode != "armed_play":
                    self._then_overdub = False
        elif cmd == "stop":
            if m in ("recording", "finishing"):
                self._then_overdub = False
                self._finish()
            self.mode, self.pos = "stopped", 0

    # ---- audio --------------------------------------------------------------
    def _process(self, x, n):
        P = self.params
        req = P["state"].value
        if req != self._applied:
            self._applied = req
            self._request(req)
        level = P["level"].tick(n)
        fb = P["feedback"].tick(n)
        out = self._out[:, :n]
        done = 0
        while done < n:
            m = n - done
            mode, q = self.mode, self._quantum()
            if mode in ("armed", "armed_play"):
                if q == 0 or self._t % q == 0:
                    if mode == "armed":
                        self._begin_record()
                    else:
                        self.mode = "overdubbing" if self._then_overdub else "playing"
                        self._then_overdub = False
                    continue
                m = min(m, q - self._t % q)
            elif mode == "finishing":
                if self.rec_len > 0 and self.rec_len % q == 0:
                    self._finish()
                    continue
                m = min(m, q - self.rec_len % q)
            elif mode == "recording":
                if self.rec_len >= self.Lmax:
                    self._finish()
                    continue
                m = min(m, self.Lmax - self.rec_len)
            elif mode in ("playing", "overdubbing"):
                m = min(m, self.length - self.pos)
            sl = slice(done, done + m)
            xs = x[:, sl]
            if mode in ("recording", "finishing"):
                self.buf[:, self.rec_len:self.rec_len + m] = xs
                self.rec_len += m
                out[:, sl] = xs
            elif mode in ("playing", "overdubbing"):
                loop = self.buf[:, self.pos:self.pos + m]
                np.multiply(loop, level[sl], out=out[:, sl])
                out[:, sl] += xs
                if mode == "overdubbing":
                    self.buf[:, self.pos:self.pos + m] = loop * fb[sl] + xs
                self.pos += m
                if self.pos >= self.length:
                    self.pos = 0
            else:
                out[:, sl] = xs
            self._t += m
            done += m
        return out
