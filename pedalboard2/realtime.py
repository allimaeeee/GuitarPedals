"""Real-time host: electric guitar in -> board -> stereo out (sounddevice / PortAudio).

The audio callback does only this: drain pending control events, copy the guitar
channel into a (1, n) float64 block, ``board.process`` it, write float32 stereo
to the output (with a safety clip).  It is the *same* ``Board`` the offline
``render()`` uses.  Parameter changes from the REPL / other threads go through a
queue and are applied at the start of the next callback, so only the audio
thread ever touches the pedals.

Run:
    python -m pedalboard2.realtime --list-devices
    python -m pedalboard2.realtime --preset crunch --input 1 --output 2 --block 128
    python -m pedalboard2.realtime --bench            # callback load without audio hardware
    python -m pedalboard2.realtime --bench-compare    # numba vs the pure-Python fallback

USE HEADPHONES: guitar -> speakers -> pickups is a feedback loop.

Real-time caveats (honest list): numpy allocates small temporaries inside
pedals, Python's GC and the GIL are not real-time safe, and changing a *switch*
parameter or re-ordering deep-copies pedals inside the callback (a few ms for
the reverb).  At 128 samples @ 48 kHz the budget is 2.67 ms per callback; use
``--bench`` to see how much of it a preset uses.
"""
import argparse
import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

from .spectro import Tap

from .board import Board

# Presets ship inside the package as JSON files.
PRESET_DIR = Path(__file__).resolve().parent / "presets"


# Names (file stems) of all bundled presets.
def list_presets():
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


# Accept either a bundled preset name or a path to a JSON file.
def load_board(spec, sr, block, channels=1):
    """Board from a preset name (``crunch``) or a JSON path."""
    path = Path(spec)
    if not path.exists():
        path = PRESET_DIR / f"{spec}.json"
    if not path.exists():
        raise FileNotFoundError(f"no preset {spec!r}; presets: {list_presets()}")
    return Board.load(path, sr=sr, max_block=block, channels=channels)


# Import sounddevice lazily so everything else works without it, with a helpful message if it is missing.
def _sd():
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("sounddevice is not installed in this Python (%s).\nActivate the project venv "
                 "(~/Downloads/CMU/2026/Fall 2026/ICM/.venv) or `pip install sounddevice`." % sys.executable)
    return sd


# One line per audio device: index, name, channel counts, default sample rate.
def list_devices():
    sd = _sd()
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append(f"{i:3d} {d['name'][:40]:40s} in={d['max_input_channels']} out={d['max_output_channels']} "
                   f"{d['default_samplerate']:.0f} Hz")
    return "\n".join(out)


# Callback timing counters used to judge whether the board keeps up in real time.
class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.callbacks = 0
        self.total = 0.0
        self.max = 0.0
        self.max_load = 0.0
        self.over_budget = 0
        # xruns = PortAudio under/overflow reports (audible glitches).
        self.xruns = 0           # PortAudio under/overflow flags
        self.errors = 0

    # budget_s = time available per callback (block / sample rate). load = time used / budget.
    def summary(self, budget_s):
        n = max(self.callbacks, 1)
        return (f"callbacks={self.callbacks} mean={1e3 * self.total / n:.3f} ms max={1e3 * self.max:.3f} ms "
                f"budget={1e3 * budget_s:.3f} ms mean-load={100 * self.total / n / budget_s:.1f}% "
                f"max-load={100 * self.max_load:.1f}% over-budget={self.over_budget} xruns={self.xruns} errors={self.errors}")


# Owns the board and the audio stream. Only the audio callback touches the pedals; other threads use the queue.
class RealtimeHost:
    def __init__(self, board, samplerate=48000, blocksize=128, in_channel=0, out_channels=2,
                 in_channels=1, input_device=None, output_device=None, master_db=0.0):
        self.sr, self.block = int(samplerate), int(blocksize)
        # Which hardware input carries the guitar, and how many channels to open.
        self.in_channel, self.in_channels, self.out_channels = in_channel, max(in_channels, in_channel + 1), out_channels
        self.input_device, self.output_device = input_device, output_device
        # Output gain as a linear factor (from dB).
        self.master = 10.0 ** (master_db / 20.0)
        self.board = board
        # The live board is mono-in: one guitar channel.
        self.board.prepare(self.sr, self.block, 1)
        # _old / _fade_*: previous board kept running while a newly loaded preset fades in.
        self._old = None                           # previous board during a preset cross-fade
        self._fade_pos = self._fade_len = 0
        # Thread-safe queue of control events (UI thread -> audio thread).
        self.q = queue.SimpleQueue()
        # Taps record recent input/output audio so the UI can draw spectrograms.
        self.tap_in, self.tap_out = Tap(), Tap()    # the last ~0.4 s of what comes in / goes out (for the spectrograms)
        self._mono = np.zeros(max(self.block * 4, 4096), dtype=np.float32)
        self.stats = Stats()
        self.last_error = None
        self.stream = None
        # Seconds available per callback.
        self.budget = self.block / self.sr

    # ---- control (any thread) ---------------------------------------------
    # Safe from any thread: queue an event; the callback applies it at the start of its next block.
    def submit(self, event):
        """event: a Board event tuple ("param"|"order"|"bypass"|"state", ...) or ("board", Board)."""
        self.q.put(event)

    # Build and warm up the new board OFF the audio thread, so the callback only has to swap it in.
    def load_preset(self, spec):
        """Build + warm up the new board on the calling thread, then swap it in click-free."""
        new = load_board(spec, self.sr, self.block)
        warmup(new, self.block)
        self.submit(("board", new))

    # ---- audio ----------------------------------------------------------------
    # Apply every queued event; the callback calls this first.
    def _drain(self):
        while True:
            try:
                ev = self.q.get_nowait()
            except queue.Empty:
                return
            try:
                # A whole new board: keep the old one for a 30 ms equal-power cross-fade.
                if ev[0] == "board":
                    self._old, self.board = self.board, ev[1]
                    self._fade_pos, self._fade_len = 0, int(0.03 * self.sr)
                else:
                    self.board.apply_event(ev)
            # A bad command is recorded but must never stop the audio.
            except Exception as e:                 # a bad command must not kill the stream
                self.last_error = repr(e)
                self.stats.errors += 1

    # Called by PortAudio for every block: input -> board -> output.
    def callback(self, indata, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        if status:
            self.stats.xruns += 1
        try:
            # 1. Apply pending control changes.
            self._drain()
            # 2. Take the guitar channel as a (1, n) float64 block.
            x = indata[:, self.in_channel].astype(np.float64)[None, :]
            y = self.board.process(x)
            # 3. During a preset change, run both boards and blend.
            if self._old is not None:               # equal-power preset cross-fade
                yo = self._old.process(x)
                pos = np.minimum((self._fade_pos + np.arange(1, frames + 1)) / self._fade_len, 1.0)
                if yo.shape[0] != y.shape[0]:
                    yo = np.broadcast_to(yo[:1], y.shape) if yo.shape[0] < y.shape[0] else yo[:y.shape[0]]
                y = yo * np.cos(0.5 * np.pi * pos) + y * np.sin(0.5 * np.pi * pos)
                self._fade_pos += frames
                if self._fade_pos >= self._fade_len:
                    self._old = None
            # 4. Write to the output: apply master gain, copy mono to both channels, hard-clip for safety.
            outdata[:] = 0.0
            nout = min(y.shape[0], self.out_channels)
            outdata[:, :nout] = y[:nout].T * self.master
            if y.shape[0] == 1 and self.out_channels > 1:
                outdata[:, 1] = outdata[:, 0]
            np.clip(outdata, -1.0, 1.0, out=outdata)
            # 5. Feed the spectrogram taps (output tap is the left/right average).
            self.tap_in.write(indata[:, self.in_channel])
            if outdata.shape[1] > 1 and frames <= len(self._mono):
                m = self._mono[:frames]
                np.add(outdata[:, 0], outdata[:, 1], out=m)
                m *= 0.5
                self.tap_out.write(m)
            else:
                self.tap_out.write(outdata[:, 0])
        except Exception as e:
            outdata[:] = 0.0
            self.last_error = repr(e)
            self.stats.errors += 1
        # 6. Timing statistics: how much of the budget this callback used.
        dt = time.perf_counter() - t0
        s = self.stats
        s.callbacks += 1
        s.total += dt
        s.max = max(s.max, dt)
        s.max_load = max(s.max_load, dt / (frames / self.sr))
        if dt > frames / self.sr:
            s.over_budget += 1

    # Pre-compile (warmup), then open a duplex stream with the lowest-latency settings.
    def start(self):
        sd = _sd()
        nout = self.out_channels
        self.out_channels = nout
        warmup(self.board, self.block)
        self.stream = sd.Stream(device=(self.input_device, self.output_device), samplerate=self.sr,
                                blocksize=self.block, channels=(self.in_channels, nout), dtype="float32",
                                latency="low", callback=self.callback)
        self.stream.start()
        return self

    # Stop and close the audio stream.
    def stop(self):
        if self.stream is not None:
            self.stream.stop(); self.stream.close(); self.stream = None


# The first call of each numba kernel compiles it, which would blow the real-time budget, so do it on silence first.
def warmup(board, block, blocks=8):
    """Run silence through a board so JIT compilation / caches happen before the first real callback."""
    z = np.zeros((1, block))
    for _ in range(blocks):
        board.process(z)
    board.reset()


# ---- file mode: the live callback, fed from a WAV ----------------------------------
# File mode: the exact same callback as live, fed from a WAV (handy for testing without hardware).
def run_file(host, path_in, path_out):
    """Push a WAV through ``host.callback`` block by block (exactly what a live stream does)."""
    import soundfile as sf
    x, sr = sf.read(path_in, dtype="float32", always_2d=True)
    if sr != host.sr:
        raise ValueError(f"file is {sr} Hz but the host runs at {host.sr}; pass --rate {sr}")
    warmup(host.board, host.block)          # JIT-compile first, as start() does
    ch = min(host.in_channel, x.shape[1] - 1)
    n = (len(x) // host.block) * host.block
    out = np.zeros((n, host.out_channels), dtype=np.float32)
    ind = np.zeros((host.block, host.in_channels), dtype=np.float32)
    for s in range(0, n, host.block):
        ind[:, ch] = x[s:s + host.block, ch if x.shape[1] > 1 else 0]
        host.callback(ind, out[s:s + host.block], host.block, None, None)
    sf.write(path_out, out, sr)
    return out


# ---- benchmark -------------------------------------------------------------------
# Test signal: decaying plucked-note-like tones every quarter second plus a little noise.
def guitar_like(n, sr, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    x = np.zeros(n)
    for k in range(int(n / sr * 4) + 1):
        f = [82.4, 110.0, 146.8, 196.0, 247.0, 329.6][k % 6]
        t0 = int(k * sr / 4)
        tt = t[: n - t0]
        x[t0:] += 0.25 * np.exp(-3 * tt) * (np.sin(2 * np.pi * f * tt) + 0.5 * np.sin(4 * np.pi * f * tt))
    return x + 0.003 * rng.standard_normal(n)


# Measure how long board.process takes per block against the real-time budget.
def benchmark(board, sr=48000, block=128, seconds=10.0):
    """Time board.process block by block (no audio device). -> dict of ms / load stats."""
    board.prepare(sr, block, 1)
    warmup(board, block)
    x = guitar_like(int(seconds * sr), sr)
    n = (len(x) // block) * block
    times = np.empty(n // block)
    for i, s in enumerate(range(0, n, block)):
        t0 = time.perf_counter()
        board.process(x[None, s:s + block])
        times[i] = time.perf_counter() - t0
    budget = block / sr
    return {"block": block, "sr": sr, "blocks": len(times), "budget_ms": 1e3 * budget, "mean_ms": 1e3 * times.mean(),
            "p99_ms": 1e3 * np.percentile(times, 99), "max_ms": 1e3 * times.max(),
            "mean_load_pct": 100 * times.mean() / budget, "max_load_pct": 100 * times.max() / budget,
            "over_budget": int((times > budget).sum())}


# Run the benchmark for every preset and block size.
def _bench_all(blocks, seconds, presets=None):
    from .dsp._jit import HAVE_NUMBA
    rows = []
    for name in presets or list_presets():
        for b in blocks:
            board = load_board(name, 48000, b)
            r = benchmark(board, 48000, b, seconds)
            r.update(preset=name, numba=HAVE_NUMBA)
            rows.append(r)
    return rows


# Pretty-print benchmark results.
def _print_rows(rows):
    for r in rows:
        print(f"  {r['preset']:10s} block={r['block']:4d}  mean {r['mean_ms']:7.3f} ms  p99 {r['p99_ms']:7.3f}  max {r['max_ms']:7.3f}  "
              f"budget {r['budget_ms']:.2f} ms  load mean {r['mean_load_pct']:6.1f}%  max {r['max_load_pct']:6.1f}%  over-budget {r['over_budget']}")


# Run the benchmark with numba, then again in a subprocess with numba disabled.
def bench_compare(blocks=(128, 256), seconds=6.0, fallback_seconds=1.0):
    print(f"numba path ({seconds:.0f} s of audio per case):")
    rows = _bench_all(blocks, seconds)
    _print_rows(rows)
    print(f"pure-Python fallback, PEDALBOARD_NO_NUMBA=1 ({fallback_seconds:.0f} s of audio per case):")
    env = dict(os.environ, PEDALBOARD_NO_NUMBA="1")
    # DIFFERS from pedalboard/: only the module path (pedalboard.realtime vs pedalboard2.realtime) here and in the usage text.
    cmd = [sys.executable, "-m", "pedalboard2.realtime", "--bench-json", "--bench-seconds", str(fallback_seconds),
           "--block", ",".join(map(str, blocks))]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        return
    _print_rows(json.loads(r.stdout.strip().splitlines()[-1]))


# ---- REPL ------------------------------------------------------------------------
# Commands accepted by the interactive prompt.
HELP = """commands:
  presets                      list presets          load <name|path>   switch preset (click-free)
  list                         pedals in order        show <pedal>       parameters of a pedal
  set <pedal> <param> <value>  change a parameter     bypass <pedal> on|off
  order <p1> <p2> ...          re-route (cross-fade)  save <path>        save current board as JSON
  stats [reset]                callback load / xruns  devices            list audio devices
  master <dB>                  output gain            help / quit"""


# Parse a command-line value as a number if possible, otherwise keep it as text (for choice params).
def _val(s):
    try:
        return float(s)
    except ValueError:
        return s


# Interactive prompt for tweaking the board while audio runs.
def repl(host):
    print(HELP)
    while True:
        try:
            line = input("pedalboard> ").strip()
        except (EOFError, KeyboardInterrupt):
            break
        if not line:
            continue
        cmd, *a = line.split()
        try:
            if cmd in ("quit", "exit", "q"):
                break
            elif cmd == "help":
                print(HELP)
            elif cmd == "presets":
                print(", ".join(list_presets()))
            elif cmd == "load":
                host.load_preset(a[0]); print("loading", a[0])
            elif cmd == "list":
                print(" -> ".join(f"{p.name}{' (bypassed)' if p.bypass else ''}" for p in host.board.pedals))
            elif cmd == "show":
                p = host.board.find(a[0])
                for k, v in p.params.items():
                    rng = f" [{v.min}..{v.max}]" if v.min is not None else (f" {v.choices}" if v.choices else "")
                    print(f"  {k} = {v.value}{rng} {v.unit}")
            # Control commands are queued with submit() so they run on the audio thread.
            elif cmd == "set":
                host.submit(("param", a[0], a[1], _val(a[2]))); print("ok")
            elif cmd == "bypass":
                host.submit(("bypass", a[0], a[1].lower() in ("on", "1", "true", "yes"))); print("ok")
            elif cmd == "order":
                host.submit(("order", a)); print("ok")
            elif cmd == "save":
                host.board.save(a[0]); print("saved", a[0])
            elif cmd == "stats":
                if a and a[0] == "reset":
                    host.stats.reset()
                print(host.stats.summary(host.budget), "| last error:", host.last_error)
            elif cmd == "devices":
                print(list_devices())
            elif cmd == "master":
                host.master = 10.0 ** (float(a[0]) / 20.0)
            else:
                print("unknown command; type help")
        except Exception as e:
            print("error:", repr(e))
    host.stop()


# Command-line entry point: list devices, benchmark, process a file, or run live.
def main(argv=None):
    ap = argparse.ArgumentParser(description="Real-time guitar pedalboard host")
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--input", type=int, default=None, help="input device index")
    ap.add_argument("--output", type=int, default=None, help="output device index")
    ap.add_argument("--in-channel", type=int, default=0, help="which input channel the guitar is on (0 = input 1)")
    ap.add_argument("--rate", type=int, default=None, help="sample rate (default: output device's)")
    ap.add_argument("--block", default="128", help="block size (128-256 typical); --bench accepts a comma list")
    ap.add_argument("--preset", default="clean")
    ap.add_argument("--master-db", type=float, default=0.0)
    ap.add_argument("--file", default=None, help="process this WAV through the live callback instead of the sound card")
    ap.add_argument("--out", default="realtime_out.wav", help="output WAV for --file")
    ap.add_argument("--bench", action="store_true", help="measure callback load (no audio hardware)")
    ap.add_argument("--bench-compare", action="store_true", help="numba vs pure-Python fallback")
    ap.add_argument("--bench-json", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--bench-seconds", type=float, default=8.0)
    args = ap.parse_args(argv)
    blocks = [int(b) for b in str(args.block).split(",")]
    if args.list_devices:
        print(list_devices()); return
    if args.bench_compare:
        bench_compare(tuple(blocks), seconds=min(args.bench_seconds, 6.0)); return
    if args.bench or args.bench_json:
        rows = _bench_all(blocks if len(blocks) > 1 else [blocks[0]], args.bench_seconds)
        if args.bench_json:
            print(json.dumps(rows))
        else:
            _print_rows(rows)
        return
    if args.file:
        import soundfile as sf
        sr = args.rate or sf.info(args.file).samplerate
        host = RealtimeHost(load_board(args.preset, sr, blocks[0]), sr, blocks[0], in_channel=args.in_channel,
                            master_db=args.master_db)
        run_file(host, args.file, args.out)
        print(f"wrote {args.out}\n{host.stats.summary(host.budget)}")
        return
    # Live mode: default to the output device's sample rate, build the board, start the stream, then enter the prompt.
    sd = _sd()
    sr = args.rate or int(sd.query_devices(args.output, "output")["default_samplerate"])
    board = load_board(args.preset, sr, blocks[0])
    host = RealtimeHost(board, sr, blocks[0], in_channel=args.in_channel, input_device=args.input,
                        output_device=args.output, master_db=args.master_db)
    host.start()
    print(f"running: preset={args.preset} sr={sr} block={blocks[0]} ({1e3 * blocks[0] / sr:.2f} ms/block)  -- use headphones")
    repl(host)


if __name__ == "__main__":
    main()
