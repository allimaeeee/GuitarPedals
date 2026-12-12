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
    # max_seconds sets the memory reserved for the loop (a constructor option, since it sizes a buffer).
    def __init__(self, name=None, max_seconds=20.0, **params):
        self.max_seconds = float(max_seconds)
        super().__init__(name, **params)

    def config(self):
        return {"max_seconds": self.max_seconds}

    # state is the foot-switch. switch=False: changes are applied instantly instead of cross-faded.
    def _setup(self):
        self.add("state", "stop", choices=["stop", "record", "overdub", "play", "clear"], switch=False)
        self.add("level", 1.0, min=0.0, max=1.5)
        self.add("feedback", 1.0, min=0.0, max=1.0)
        self.add("quantize", "off", choices=["off", "beat", "bar"], switch=False)
        self.add("bpm", 120.0, min=30.0, max=300.0, unit="bpm", smoothing_ms=0.0)
        self.add("beats_per_bar", 4.0, min=1.0, max=16.0, smoothing_ms=0.0)

    # Pre-allocate the whole loop buffer so recording never allocates memory in the audio thread.
    def _prepare(self):
        self.Lmax = int(self.max_seconds * self.sr)
        self.buf = np.zeros((self.nch, self.Lmax))

    # mode = what the looper is doing right now (the state param is only the REQUEST); length = loop length once fixed; rec_len = samples recorded so far; pos = playback position.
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
    # Samples in one beat (or one bar). 0 means quantising is off.
    def _quantum(self):
        q = self.params["quantize"].value
        if q == "off":
            return 0
        beat = 60.0 / self.params["bpm"].value * self.sr
        return max(int(round(beat * (self.params["beats_per_bar"].value if q == "bar" else 1.0))), 1)

    # Start recording into an empty buffer.
    def _begin_record(self):
        self.buf[:] = 0.0
        self.length = self.rec_len = self.pos = 0
        self.mode = "recording"

    # Fix the loop length and fade both ends by 2 ms so the join between end and start doesn't click.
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

    # React to a state change. With quantize on, actions wait for the next beat/bar line (armed / finishing modes).
    def _request(self, cmd):
        m, q = self.mode, self._quantum()
        # clear: wipe everything and return to idle.
        if cmd == "clear":
            self.buf[:] = 0.0
            self.mode, self.length, self.rec_len, self.pos = "idle", 0, 0, 0
            self.params["state"].value = self._applied = "stop"
            return
        # record: start now if on the grid (or unquantised), otherwise arm and wait for the grid.
        if cmd == "record":
            if q == 0 or self._t % q == 0:
                self._begin_record()
            else:
                self.mode = "armed"
        # play / overdub: ends a recording (waiting for a whole number of beats if quantised), or switches between playing and overdubbing.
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
        # stop: finish any recording in progress, then halt playback.
        elif cmd == "stop":
            if m in ("recording", "finishing"):
                self._then_overdub = False
                self._finish()
            self.mode, self.pos = "stopped", 0

    # ---- audio --------------------------------------------------------------
    # Notice a changed state request on the first sample of the block (render() splits blocks at events).
    def _process(self, x, n):
        P = self.params
        req = P["state"].value
        if req != self._applied:
            self._applied = req
            self._request(req)
        # level/feedback are per-sample smoothed arrays.
        level = P["level"].tick(n)
        fb = P["feedback"].tick(n)
        out = self._out[:, :n]
        done = 0
        # Work in segments that don't cross a mode change, a grid line, a buffer end or the loop end.
        while done < n:
            m = n - done
            mode, q = self.mode, self._quantum()
            # Armed: wait for the grid line, then switch mode without consuming audio (`continue` re-evaluates).
            if mode in ("armed", "armed_play"):
                if q == 0 or self._t % q == 0:
                    if mode == "armed":
                        self._begin_record()
                    else:
                        self.mode = "overdubbing" if self._then_overdub else "playing"
                        self._then_overdub = False
                    continue
                m = min(m, q - self._t % q)
            # Finishing: keep recording until the length is a whole number of beats/bars.
            elif mode == "finishing":
                if self.rec_len > 0 and self.rec_len % q == 0:
                    self._finish()
                    continue
                m = min(m, q - self.rec_len % q)
            # Recording: stop automatically when the buffer is full.
            elif mode == "recording":
                if self.rec_len >= self.Lmax:
                    self._finish()
                    continue
                m = min(m, self.Lmax - self.rec_len)
            # Playing: segment ends at the loop end so the position can wrap.
            elif mode in ("playing", "overdubbing"):
                m = min(m, self.length - self.pos)
            # Handle this segment of the block.
            sl = slice(done, done + m)
            xs = x[:, sl]
            # Recording: store the input and pass it through so you can hear yourself.
            if mode in ("recording", "finishing"):
                self.buf[:, self.rec_len:self.rec_len + m] = xs
                self.rec_len += m
                out[:, sl] = xs
            # Playing: loop * level + live input. Overdub also writes the mix back into the loop (feedback < 1 fades older layers).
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
            # Advance the transport clock used for quantisation.
            self._t += m
            done += m
        return out
