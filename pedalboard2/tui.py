"""Terminal interface for the real-time pedalboard (curses).

    python -m pedalboard2.tui                       # connect screen first, then the pedal browser
    python -m pedalboard2.tui --input 3 --output 1  # preselect devices (still shows the instructions)
    python -m pedalboard2.tui --no-audio            # browse and tweak pedals silently (no sound card needed)

Screens
  CONNECT  step-by-step connection instructions, choose input / output device, start audio.
  MAIN     the pedal browser.  The big name in the middle is the pedal you are hearing.

Main-screen keys
  Left / Right   previous / next pedal (cycles through every effect)
  l or Enter     choose the pedal from a list
  Up / Down      select a parameter           + / -   change it      r  reset it
  b              bypass the pedal             m       Single-pedal <-> Preset-board mode
  p              choose a preset (board mode) c       connection screen
  v              show / hide two live spectrograms (input vs output, while audio is live)
  q              quit

In *single-pedal* mode only the chosen effect is in the signal path.  In *board* mode a
preset chain is loaded and Left/Right move the focus along it (bypass / parameters act on
the focused pedal).  Changing pedal or preset builds the new chain off the audio thread and
swaps it in with a 30 ms cross-fade (see realtime.py), so switching never clicks.

The logic lives in ``Browser`` (no curses, unit-tested); ``run()`` only draws it.
"""
import argparse
import re
import textwrap
import time

import numpy as np

from . import pedals  # noqa: F401  (registers every pedal class)
from .board import Board
from .core import REGISTRY
from .realtime import RealtimeHost, list_presets, load_board, warmup
from .spectro import Spectrogram, freq_label, ramp_text

# Seconds of audio per spectrogram column.
HOP = 0.05                 # seconds per spectrogram column
N_LEVELS = 16
# xterm-256 colour numbers for the 16 spectrogram levels (quiet -> loud).
RAMP_256 = [16, 17, 53, 89, 125, 161, 197, 203, 209, 215, 221, 227, 228, 229, 230, 231]   # black -> purple -> orange -> white

# The order pedals appear when browsing.
EFFECT_ORDER = ["Gain", "Overdrive", "Fuzz", "Distortion", "Amp", "Delay", "Chorus", "Phaser", "Univibe", "Reverb", "PitchShifter", "Octaver", "Tuner", "Looper"]
# Overrides for display names (empty: names are derived from the class name).
SPECIAL_NAMES = {}

# Instructions shown on the connect screen.
CONNECT_TEXT = [
    "1. Plug the USB audio interface into the Mac.",
    "2. Plug the guitar into interface INPUT 1 and set it to INST / Hi-Z (not LINE).",
    "3. Plug HEADPHONES into the interface's headphone jack. Never use speakers: feedback.",
    "4. Raise the gain until the guitar peaks near -12 dBFS; turn the interface's direct monitor OFF.",
    "5. Audio MIDI Setup: set the interface to 48000 Hz. Allow microphone access for this terminal.",
    "6. Choose the input (i) and output (o) devices below (use the interface for both), then press Enter.",
    "Block size 128 = low latency; if you hear dropouts restart with --block 256. Bluetooth is not suitable.",
]


# 'PitchShifter' -> 'Pitch Shifter': insert a space before each inner capital.
def pretty(class_name):
    return SPECIAL_NAMES.get(class_name) or re.sub(r"(?<!^)(?=[A-Z])", " ", class_name)


# sounddevice is optional: None means silent browsing only.
def _sounddevice():
    try:
        import sounddevice as sd
        return sd
    except ImportError:
        return None


# Split a pedal's docstring into a one-line summary and a how-it-works paragraph, stripping markdown.
def describe(cls):
    """(one-line summary, wrapped 'how it works' paragraph) from a pedal's docstring."""
    import sys
    doc = (cls.__doc__ or getattr(sys.modules.get(cls.__module__), "__doc__", "") or "").strip()
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", doc) if p.strip()]
    clean = lambda t: re.sub(r"\*\*|`", "", t)
    summary = clean(paras[0].splitlines()[0]) if paras else cls.__name__
    body = clean(paras[1]) if len(paras) > 1 else ""
    return summary, body


# Short numeric display (3 significant digits).
def fmt_value(v):
    return f"{v:.3g}" if isinstance(v, float) else str(v)


# All UI state and logic, with no curses calls, so it can be unit-tested; run() only draws it.
class Browser:
    """Pedal browser state machine.  ``host`` is a RealtimeHost, or None for silent browsing."""

    def __init__(self, sr=48000, block=128, preset="clean", in_dev=None, out_dev=None, in_channel=0,
                 start_effect="Overdrive"):
        self.sr, self.block, self.preset = int(sr), int(block), preset
        self.in_dev, self.out_dev, self.in_channel = in_dev, out_dev, in_channel
        self.host = None
        self.audio_error = ""
        self.msg = ""
        # Pedal classes available to browse, in display order.
        self.effects = [(n, REGISTRY[n]) for n in EFFECT_ORDER if n in REGISTRY]
        names = [n for n, _ in self.effects]
        self.eidx = names.index(start_effect) if start_effect in names else 0
        # pedal = audition one effect alone; board = a whole preset chain.
        self.mode = "pedal"          # "pedal" (one effect) or "board" (preset chain)
        self.focus = 0               # index into board.pedals (board mode)
        self.pidx = 0                # selected parameter
        # True when the chain must be rebuilt; the rebuild is deferred until no key is waiting so held keys stay responsive.
        self.dirty = False
        self.view = "controls"       # "controls" or "spectrum" (two live spectrograms)
        # Remembered by the spectrogram view so run() can paint coloured cells over the text.
        self.cell_rows = {}          # screen line -> (x, levels) so run() can colour the spectrogram cells
        self._last_tick = None
        self._new_spectra()
        # DIFFERS from pedalboard/: pedalboard/ builds through _build(), which falls back to a pass-through Gain and sets self.todo when a pedal
        # is not implemented. Here every pedal is implemented, so the board is built directly.
        self.board = self._make_board()
        warmup(self.board, self.block)

    # ---- building the signal path ------------------------------------------
    # Build the board for the current mode.
    def _make_board(self):
        if self.mode == "pedal":
            _, cls = self.effects[self.eidx]
            return Board([cls(name="fx")], sr=self.sr, max_block=self.block, channels=1)
        return load_board(self.preset, self.sr, self.block)

    # Build + warm up the new board off the audio thread and hand it to the host for a cross-faded swap.
    def commit(self):
        """Build + warm up the pending board and swap it in (call when no key is arriving)."""
        if not self.dirty:
            return False
        self.dirty = False
        board = self._make_board()
        warmup(board, self.block)
        self.board = board
        self.focus = min(self.focus, len(board.pedals) - 1)
        self.pidx = 0
        if self.host is not None:
            self.host.submit(("board", board))
        return True

    # Send to the audio thread when live, otherwise apply directly.
    def _send(self, event):
        if self.host is not None:
            self.host.submit(event)
        else:
            self.board.apply_event(event)

    # ---- navigation -----------------------------------------------------------
    # The pedal whose parameters are being edited.
    def current(self):
        return self.board.pedals[self.focus] if self.mode == "board" else self.board.pedals[0]

    @property
    # Big name shown on screen.
    def title(self):
        if self.mode == "pedal":
            return pretty(self.effects[self.eidx][0])
        return pretty(type(self.current()).__name__)

    @property
    # (index, total) for the 'pedal x of y' text.
    def position(self):
        if self.mode == "pedal":
            return self.eidx + 1, len(self.effects)
        return self.focus + 1, len(self.board.pedals)

    # Move to the previous/next pedal, wrapping around.
    def step(self, direction):
        """Left (-1) / Right (+1): previous / next pedal."""
        if self.mode == "pedal":
            self.eidx = (self.eidx + direction) % len(self.effects)
            self.dirty = True
        else:
            self.focus = (self.focus + direction) % len(self.board.pedals)
        self.pidx = 0

    # Jump straight to an effect picked from the list.
    def choose_effect(self, index):
        self.mode, self.eidx, self.pidx, self.dirty = "pedal", index % len(self.effects), 0, True

    # Switch to board mode with the chosen preset.
    def load_preset(self, name):
        self.mode, self.preset, self.focus, self.pidx, self.dirty = "board", name, 0, 0, True

    # Toggle between single-pedal and preset-board mode.
    def switch_mode(self):
        self.mode = "board" if self.mode == "pedal" else "pedal"
        self.focus = self.pidx = 0
        self.dirty = True

    # Move the parameter cursor, wrapping around.
    def select_param(self, direction):
        # DIFFERS from pedalboard/: pedalboard/ shows no parameters while self.todo is set.
        n = len(self.current().params)
        if n:
            self.pidx = (self.pidx + direction) % n

    # ---- parameters -----------------------------------------------------------------
    # The pedal and the parameter currently selected.
    def _param(self):
        ped = self.current()
        items = list(ped.params.items())
        if not items:
            return ped, None, None
        return ped, *items[self.pidx % len(items)]

    # Change the selected parameter by 1/40 of its range per step (a ratio for log params; the next choice for choice params).
    def adjust(self, direction, steps=1):
        ped, name, prm = self._param()
        if prm is None:
            return
        v = prm.value
        if prm.choices:
            new = prm.choices[(prm.choices.index(v) + direction) % len(prm.choices)]
        elif prm.log:
            new = v * (prm.max / prm.min) ** (direction * steps / 40.0)
        else:
            new = v + direction * steps * (prm.max - prm.min) / 40.0
        self._send(("param", ped.name, name, new))

    # Back to the parameter's default value.
    def reset_param(self):
        ped, name, prm = self._param()
        if prm is not None:
            self._send(("param", ped.name, name, prm.default))

    # Flip the focused pedal's bypass.
    def toggle_bypass(self):
        ped = self.current()
        self._send(("bypass", ped.name, not ped.bypass))

    # ---- audio connection ----------------------------------------------------------------
    # Human-readable name of a device for the connect screen.
    def device_name(self, index, kind):
        sd = _sounddevice()
        if sd is None:
            return "(sounddevice not installed)"
        try:
            info = sd.query_devices(index if index is not None else sd.default.device[0 if kind == "input" else 1])
            return f"[{info['index'] if 'index' in info else index}] {info['name']}"
        except Exception:
            return "(default)" if index is None else f"[{index}]"

    # Devices with at least one channel in the wanted direction.
    def device_list(self, kind):
        """[(index, label)] of devices that have input (or output) channels."""
        sd = _sounddevice()
        if sd is None:
            return []
        key = "max_input_channels" if kind == "input" else "max_output_channels"
        return [(i, f"{i:3d}  {d['name']}  ({d[key]} ch, {d['default_samplerate']:.0f} Hz)")
                for i, d in enumerate(sd.query_devices()) if d[key] > 0]

    # Open the live stream: take the sample rate from the output device, rebuild the board at that rate, start the host.
    def start_audio(self):
        """Open the live stream with the selected devices.  Returns True on success."""
        sd = _sounddevice()
        self.audio_error = ""
        if sd is None:
            self.audio_error = "sounddevice is not installed in this Python (activate the project venv)."
            return False
        try:
            self.stop_audio()
            out = sd.query_devices(self.out_dev if self.out_dev is not None else sd.default.device[1], "output")
            self.sr = int(out["default_samplerate"])
            self._new_spectra()
            self.dirty = True
            self.commit()
            self.host = RealtimeHost(self.board, self.sr, self.block, in_channel=self.in_channel,
                                     in_channels=self.in_channel + 1, input_device=self.in_dev,
                                     output_device=self.out_dev).start()
            return True
        except Exception as e:
            self.host = None
            self.audio_error = f"{type(e).__name__}: {e}"
            return False

    # ---- spectrograms ----------------------------------------------------------------
    # Fresh spectrogram histories (sample rate may have changed).
    def _new_spectra(self):
        self.spec_in, self.spec_out = Spectrogram(self.sr), Spectrogram(self.sr)
        self._last_tick = None

    # Switch between the controls view and the spectrogram view.
    def toggle_view(self):
        self.view = "spectrum" if self.view == "controls" else "controls"

    # Called every loop: add as many spectrogram columns as wall-clock time says (at most 4, so a stall can't flood it).
    def tick(self, now=None):
        """Add one spectrogram column per HOP seconds of wall-clock time (only while audio is live)."""
        now = time.monotonic() if now is None else now
        if self.host is None:
            self._last_tick = None
            return 0
        if self._last_tick is None:
            self._last_tick = now
            return 0
        n = min(int((now - self._last_tick) / HOP), 4)
        if n >= 1:
            self._last_tick = now
            for _ in range(n):
                self.spec_in.push(self.host.tap_in.latest(self.spec_in.nfft))
                self.spec_out.push(self.host.tap_out.latest(self.spec_out.nfft))
        return n

    # Lay out the screen for the spectrogram view: header, parameters, then two stacked spectrograms.
    def _spectrum_lines(self, width, height):
        ped = self.current()
        pos, total = self.position
        mode = "SINGLE PEDAL" if self.mode == "pedal" else f"PRESET BOARD: {self.preset}"
        lines = [("title", f" PEDALBOARD   mode: {mode}   view: spectrograms"[:width]),
                 ("dim", self.status_line()[:width]),
                 ("big", f"<   {self.title.upper()}   >".center(width)),
                 ("dim", f"pedal {pos} of {total}      bypass: {'ON' if ped.bypass else 'off'}".center(width))]
        lines += [("ok", "  " + t[:width - 2]) for t in self.extra_lines()[:2]]
        lines += self.param_rows(width, 1)
        footer = [("title", " <-/->: pedal   Up/Down: param   +/-: change   r: reset   b: bypass   v: controls"[:width]),
                  ("title", " m: single/board   p: preset   l: list   c: connect   q: quit"[:width])]
        if self.msg:
            footer.insert(0, ("bad", " " + self.msg[:width - 2]))
        self.cell_rows = {}
        # Rows available for each of the two spectrograms.
        panel = (height - len(lines) - len(footer) - 2) // 2          # rows per spectrogram (each has a title line)
        if panel < 3:
            lines.append(("bad", " window too small for the spectrograms - make it taller, or press v"[:width]))
            while len(lines) < height - len(footer):
                lines.append(("normal", ""))
            return (lines + footer)[:height]
        x0 = 6
        cols = max(width - x0 - 1, 8)
        for label, spec in (("INPUT: your guitar, before the pedals", self.spec_in),
                            ("OUTPUT: after the pedals", self.spec_out)):
            lines.append(("title", f" {label}   (newest at right, {cols * HOP:.0f} s shown)"[:width]))
            grid, freqs = spec.grid(panel, cols, N_LEVELS), spec.row_freqs(panel)
            marks = {}
            # Frequency labels on the left: the row nearest each of these frequencies.
            for hz in (100, 300, 1000, 3000, 10000):
                r = int(np.argmin(np.abs(np.log(freqs / hz))))
                marks.setdefault(r, freq_label(hz))
            for r in range(panel):
                self.cell_rows[len(lines)] = (x0, grid[r])
                lines.append(("normal", f"{marks.get(r, ''):>4s} |" + ramp_text(grid[r], N_LEVELS)))
        while len(lines) < height - len(footer):
            lines.append(("normal", ""))
        return (lines + footer)[:height]

    # Stop the stream (always clears self.host, even on error).
    def stop_audio(self):
        if self.host is not None:
            try:
                self.host.stop()
            finally:
                self.host = None

    # ---- text for the screens (drawing is done elsewhere) ----------------------------------
    # One-line audio health: LIVE or OFF, sample rate, block size, CPU load, xruns.
    def status_line(self):
        if self.host is None:
            return "AUDIO: OFF (silent browsing)  -  press c to connect"
        s = self.host.stats
        load = 100 * s.total / max(s.callbacks, 1) / self.host.budget
        err = f"  ERROR: {self.host.last_error}" if self.host.last_error else ""
        return f"AUDIO: LIVE  {self.sr} Hz / {self.block}  load {load:.0f}%  xruns {s.xruns}{err}"

    # Pedal-specific readouts: the tuner's note, the looper's state.
    def extra_lines(self):
        ped = self.current()
        if hasattr(ped, "note") and hasattr(ped, "cents"):                # Tuner
            if ped.note:
                return [f"Hearing: {ped.note}   {ped.cents:+.0f} cents   {ped.frequency:.1f} Hz"]
            return ["Hearing: (play a note)"]
        if hasattr(ped, "mode") and hasattr(ped, "length") and hasattr(ped, "pos"):   # Looper
            return [f"Loop: {ped.mode}   length {ped.length / self.sr:.2f} s"]
        return []

    # Row of pedal names with the current one in brackets, scrolled to keep it centred.
    def strip(self, width):
        """One line listing the effect names with the current one in brackets, centred."""
        if self.mode == "board":
            names = [pretty(type(p).__name__) for p in self.board.pedals]
            cur = self.focus
        else:
            names = [pretty(n) for n, _ in self.effects]
            cur = self.eidx
        cells = [f"[{n}]" if i == cur else f" {n} " for i, n in enumerate(names)]
        pre = sum(len(c) for c in cells[:cur]) + len(cells[cur]) // 2
        text = "".join(cells)
        start = max(0, min(pre - width // 2, max(len(text) - width, 0)))
        return text[start:start + width]

    # Parameter list with a 20-character bar for numeric values; scrolls to keep the selected row visible.
    def param_rows(self, width, max_rows):
        ped = self.current()
        items = list(ped.params.items())
        if not items or max_rows <= 0:
            return []
        first = max(0, min(self.pidx - max_rows // 2, len(items) - max_rows))
        rows = []
        for i in range(first, min(first + max_rows, len(items))):
            name, prm = items[i]
            sel = i == self.pidx
            if prm.choices:
                val = f"<  {prm.value}  >"
            else:
                f = (np.log(prm.value / prm.min) / np.log(prm.max / prm.min)) if prm.log else \
                    (prm.value - prm.min) / (prm.max - prm.min)
                n = int(round(20 * min(max(f, 0.0), 1.0)))
                val = f"[{'#' * n}{'-' * (20 - n)}] {fmt_value(prm.value)} {prm.unit}".rstrip()
            rows.append(("sel" if sel else "normal", f"{'>' if sel else ' '} {name:<16s} {val}"[:width]))
        return rows

    # Everything drawn on the main screen as (style, text) lines.
    def main_lines(self, width, height):
        """-> [(style, text)] for the main screen (header, name, description, params, strip, keys)."""
        # DIFFERS from pedalboard/: pedalboard/ wraps _spectrum_lines in try/except NotImplementedError and shows 'NOT WRITTEN YET'.
        if self.view == "spectrum":
            return self._spectrum_lines(width, height)
        self.cell_rows = {}
        ped = self.current()
        pos, total = self.position
        mode = "SINGLE PEDAL" if self.mode == "pedal" else f"PRESET BOARD: {self.preset}"
        # DIFFERS from pedalboard/: pedalboard/ describes the selected effect class in single-pedal mode, so the description still shows
        # when the fallback Gain is running.
        summary, body = describe(type(ped))
        lines = [("title", f" PEDALBOARD   mode: {mode}"[:width]),
                 ("dim", self.status_line()[:width]),
                 ("normal", ""),
                 ("big", f"<   {self.title.upper()}   >".center(width)),
                 ("dim", f"pedal {pos} of {total}      bypass: {'ON' if ped.bypass else 'off'}".center(width)),
                 ("normal", summary[:width].center(width))]
        wrapped = textwrap.wrap(body, max(width - 4, 20))
        if len(wrapped) > 4:
            wrapped = wrapped[:4]
            wrapped[3] = wrapped[3][:max(width - 8, 10)].rstrip() + " ..."
        for ln in wrapped:
            lines.append(("dim", "  " + ln))
        for ln in self.extra_lines():
            lines.append(("ok", "  " + ln))
        lines.append(("normal", ""))
        footer = [("normal", ""), ("dim", self.strip(width)),
                  ("title", " <-/->: pedal   l: list   Up/Down: param   +/-: change   r: reset   b: bypass"[:width]),
                  ("title", " m: single/board   p: preset   c: connect   v: spectrograms   q: quit"[:width])]
        if self.msg:
            footer.insert(0, ("bad", " " + self.msg[:width - 2]))
        room = height - len(lines) - len(footer)
        lines += self.param_rows(width, room)
        while len(lines) < height - len(footer):
            lines.append(("normal", ""))
        return (lines + footer)[:height]

    # Text for the connect screen.
    def connect_lines(self, width):
        lines = [("title", " CONNECT YOUR GUITAR "), ("normal", "")]
        lines += [("normal", " " + t) for t in CONNECT_TEXT]
        lines += [("normal", ""),
                  ("big", f" Input   (i): {self.device_name(self.in_dev, 'input')}   [guitar on input {self.in_channel + 1}  (n)]"),
                  ("big", f" Output  (o): {self.device_name(self.out_dev, 'output')}"),
                  ("normal", f" Block size: {self.block} samples   sample rate: from the output device"),
                  ("normal", "")]
        lines.append(("dim", " " + (self.status_line() if self.host is not None else "Audio: not started yet")))
        if self.audio_error:
            lines.append(("bad", " " + self.audio_error))
        lines += [("normal", ""), ("title", " Enter: start audio   d: browse without audio   n: next input channel   Esc: back   q: quit")]
        return [(s, t[:width]) for s, t in lines]


# ---------------------------------------------------------------------------------------------
# curses layer
# ---------------------------------------------------------------------------------------------
# Modal list picker drawn with curses. Returns the chosen index or None if cancelled.
def choose_from(stdscr, curses, title, items, start=0):
    """Modal list.  Up/Down/PgUp/PgDn, a letter jumps, Enter selects, Esc cancels.  -> index or None."""
    sel = start
    while True:
        h, w = stdscr.getmaxyx()
        rows = max(min(len(items), h - 6), 1)
        top = max(0, min(sel - rows // 2, len(items) - rows))
        stdscr.erase()
        stdscr.addnstr(0, 1, title, w - 2, curses.A_BOLD)
        stdscr.addnstr(1, 1, "Up/Down: move   Enter: choose   Esc: cancel   (type a letter to jump)", w - 2, curses.A_DIM)
        for r, i in enumerate(range(top, min(top + rows, len(items)))):
            attr = curses.A_REVERSE if i == sel else curses.A_NORMAL
            stdscr.addnstr(3 + r, 2, (" > " if i == sel else "   ") + items[i], w - 3, attr)
        stdscr.refresh()
        ch = stdscr.getch()
        if ch in (curses.KEY_UP, ord("k")):
            sel = (sel - 1) % len(items)
        elif ch in (curses.KEY_DOWN, ord("j")):
            sel = (sel + 1) % len(items)
        elif ch == curses.KEY_PPAGE:
            sel = max(sel - rows, 0)
        elif ch == curses.KEY_NPAGE:
            sel = min(sel + rows, len(items) - 1)
        elif ch in (10, 13, curses.KEY_ENTER):
            return sel
        elif ch in (27, ord("q")):
            return None
        elif 32 < ch < 127:
            low = [re.sub(r"^[\s\d]+", "", t).lower() for t in items]
            hits = [i for i in list(range(sel + 1, len(items))) + list(range(0, sel + 1)) if low[i].startswith(chr(ch).lower())]
            if hits:
                sel = hits[0]


# Main curses loop: set up colours, draw, read a key (50 ms timeout), dispatch.
def run(stdscr, b, start_screen):
    import curses
    curses.curs_set(0)
    stdscr.keypad(True)
    stdscr.timeout(50)
    spec_pairs = None
    # Fallback styles for terminals without colour.
    styles = {"normal": curses.A_NORMAL, "dim": curses.A_DIM, "big": curses.A_BOLD, "sel": curses.A_REVERSE,
              "title": curses.A_REVERSE, "ok": curses.A_BOLD, "bad": curses.A_BOLD}
    if curses.has_colors():
        curses.start_color()
        curses.use_default_colors()
        for k, (fg, name) in enumerate([(curses.COLOR_CYAN, "title"), (curses.COLOR_GREEN, "ok"), (curses.COLOR_RED, "bad"),
                                        (curses.COLOR_YELLOW, "big")], 1):
            curses.init_pair(k, fg, -1)
            styles[name] = styles[name] | curses.color_pair(k)
        styles["title"] |= curses.A_REVERSE
        # With 256 colours the spectrogram is drawn as coloured blocks; otherwise as characters.
        if curses.COLORS >= 256 and curses.COLOR_PAIRS > 32:       # coloured spectrogram cells (else plain characters)
            for k, code in enumerate(RAMP_256):
                curses.init_pair(20 + k, code, code)
            spec_pairs = [curses.color_pair(20 + k) for k in range(N_LEVELS)]
    # Two screens: 'connect' and 'main'.
    screen = start_screen
    while True:
        h, w = stdscr.getmaxyx()
        stdscr.erase()
        lines = b.connect_lines(w) if screen == "connect" else b.main_lines(w, h)
        for y, (style, text) in enumerate(lines[:h]):
            try:
                stdscr.addnstr(y, 0, text, w - 1, styles.get(style, curses.A_NORMAL))
            except curses.error:
                pass
        if spec_pairs is not None and screen == "main":
            for y, (x0, levels) in b.cell_rows.items():
                for i, lv in enumerate(levels):
                    try:
                        stdscr.addch(y, x0 + i, " ", spec_pairs[int(lv)])
                    except curses.error:
                        pass
        stdscr.refresh()
        # No key waiting (-1): this is the safe moment to apply a pending pedal change.
        ch = stdscr.getch()
        b.tick()
        if ch == -1:
            b.commit()                       # no key waiting: apply a pending pedal change
            continue
        b.msg = ""
        if ch in (ord("q"), ord("Q")):
            break
        # Connect-screen keys.
        if screen == "connect":
            if ch in (10, 13, curses.KEY_ENTER, ord("s")):
                if b.start_audio():
                    screen = "main"
            elif ch == ord("d"):
                b.stop_audio(); b.audio_error = ""; screen = "main"
            elif ch in (ord("i"), ord("o")):
                kind = "input" if ch == ord("i") else "output"
                items = b.device_list(kind)
                if not items:
                    b.audio_error = "no devices found (is sounddevice installed in this Python?)"
                else:
                    cur = b.in_dev if kind == "input" else b.out_dev
                    k = choose_from(stdscr, curses, f"Choose {kind.upper()} device", [t for _, t in items],
                                    [i for i, _ in items].index(cur) if cur in [i for i, _ in items] else 0)
                    if k is not None:
                        if kind == "input":
                            b.in_dev = items[k][0]
                        else:
                            b.out_dev = items[k][0]
            elif ch == ord("n"):
                b.in_channel = (b.in_channel + 1) % 4
            elif ch == 27:
                screen = "main"
            continue
        # Main-screen keys (see the module docstring).
        # ---- main screen
        if ch in (curses.KEY_LEFT, ord("a")):
            b.step(-1)
        elif ch in (curses.KEY_RIGHT, ord("d")):
            b.step(+1)
        elif ch in (curses.KEY_UP, ord("k")):
            b.select_param(-1)
        elif ch in (curses.KEY_DOWN, ord("j")):
            b.select_param(+1)
        elif ch in (ord("+"), ord("=")):
            b.adjust(+1)
        elif ch in (ord("-"), ord("_")):
            b.adjust(-1)
        elif ch in (ord("]"), ):
            b.adjust(+1, 5)
        elif ch in (ord("["), ):
            b.adjust(-1, 5)
        elif ch == ord("r"):
            b.reset_param()
        elif ch == ord("b"):
            b.toggle_bypass()
        elif ch == ord("m"):
            b.switch_mode()
        elif ch in (ord("l"), 10, 13, curses.KEY_ENTER):
            if b.mode == "pedal":
                k = choose_from(stdscr, curses, "Choose a pedal effect",
                                [f"{pretty(n):<14s} {describe(c)[0]}" for n, c in b.effects], b.eidx)
                if k is not None:
                    b.choose_effect(k)
            else:
                k = choose_from(stdscr, curses, "Choose a pedal in this preset",
                                [pretty(type(p).__name__) + ("  (bypassed)" if p.bypass else "") for p in b.board.pedals], b.focus)
                if k is not None:
                    b.focus, b.pidx = k, 0
        elif ch == ord("p"):
            names = list_presets()
            k = choose_from(stdscr, curses, "Choose a preset (loads the whole pedal chain)", names,
                            names.index(b.preset) if b.preset in names else 0)
            if k is not None:
                b.load_preset(names[k])
        elif ch == ord("v"):
            b.toggle_view()
        elif ch == ord("c"):
            screen = "connect"
        elif ch == ord("x") and b.host is not None:
            b.host.stats.reset()
    b.stop_audio()


# Command-line entry point: parse options, build the Browser, run curses.
def main(argv=None):
    import curses
    ap = argparse.ArgumentParser(description="Pedalboard terminal interface")
    ap.add_argument("--input", type=int, default=None, help="input device index (see --list-devices)")
    ap.add_argument("--output", type=int, default=None, help="output device index")
    ap.add_argument("--in-channel", type=int, default=0, help="guitar input channel (0 = input 1)")
    ap.add_argument("--block", type=int, default=128)
    ap.add_argument("--preset", default="clean", help="preset used in board mode")
    ap.add_argument("--start", default="Gain", help="pedal to start on (class name)")
    ap.add_argument("--no-audio", action="store_true", help="browse pedals without opening the sound card")
    ap.add_argument("--list-devices", action="store_true")
    args = ap.parse_args(argv)
    if args.list_devices:
        from .realtime import list_devices
        print(list_devices())
        return
    b = Browser(block=args.block, preset=args.preset, in_dev=args.input, out_dev=args.output,
                in_channel=args.in_channel, start_effect=args.start)
    try:
        curses.wrapper(run, b, "main" if args.no_audio else "connect")
    finally:
        b.stop_audio()


if __name__ == "__main__":
    main()
