"""Real-time host: electric guitar in -> board -> stereo out (sounddevice / PortAudio).

The audio callback does only this: drain pending control events, copy the guitar
channel into a (1, n) float64 block, ``board.process`` it, write float32 stereo
to the output (with a safety clip).  It is the *same* ``Board`` the offline
``render()`` uses.  Parameter changes from the REPL / other threads go through a
queue and are applied at the start of the next callback, so only the audio
thread ever touches the pedals.

Run:
    python -m pedalboard.realtime --list-devices
    python -m pedalboard.realtime --preset crunch --input 1 --output 2 --block 128
    python -m pedalboard.realtime --bench            # callback load without audio hardware
    python -m pedalboard.realtime --bench-compare    # numba vs the pure-Python fallback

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

PRESET_DIR = Path(__file__).resolve().parent / "presets"


def list_presets():
    return sorted(p.stem for p in PRESET_DIR.glob("*.json"))


def load_board(spec, sr, block, channels=1):
    """Board from a preset name (``crunch``) or a JSON path."""
    path = Path(spec)
    if not path.exists():
        path = PRESET_DIR / f"{spec}.json"
    if not path.exists():
        raise FileNotFoundError(f"no preset {spec!r}; presets: {list_presets()}")
    return Board.load(path, sr=sr, max_block=block, channels=channels)


def _sd():
    try:
        import sounddevice as sd
    except ImportError:
        sys.exit("sounddevice is not installed in this Python (%s).\nActivate the project venv "
                 "(~/Downloads/CMU/2026/Fall 2026/ICM/.venv) or `pip install sounddevice`." % sys.executable)
    return sd


def list_devices():
    sd = _sd()
    out = []
    for i, d in enumerate(sd.query_devices()):
        out.append(f"{i:3d} {d['name'][:40]:40s} in={d['max_input_channels']} out={d['max_output_channels']} "
                   f"{d['default_samplerate']:.0f} Hz")
    return "\n".join(out)


class Stats:
    def __init__(self):
        self.reset()

    def reset(self):
        self.callbacks = 0
        self.total = 0.0
        self.max = 0.0
        self.max_load = 0.0
        self.over_budget = 0
        self.xruns = 0           # PortAudio under/overflow flags
        self.errors = 0

    def summary(self, budget_s):
        n = max(self.callbacks, 1)
        return (f"callbacks={self.callbacks} mean={1e3 * self.total / n:.3f} ms max={1e3 * self.max:.3f} ms "
                f"budget={1e3 * budget_s:.3f} ms mean-load={100 * self.total / n / budget_s:.1f}% "
                f"max-load={100 * self.max_load:.1f}% over-budget={self.over_budget} xruns={self.xruns} errors={self.errors}")


class RealtimeHost:
    def __init__(self, board, samplerate=48000, blocksize=128, in_channel=0, out_channels=2,
                 in_channels=1, input_device=None, output_device=None, master_db=0.0, di_out=None):
        self.sr, self.block = int(samplerate), int(blocksize)
        self.in_channel, self.in_channels, self.out_channels = in_channel, max(in_channels, in_channel + 1), out_channels
        self.input_device, self.output_device = input_device, output_device
        self.di_out = di_out                       # e.g. (2, 3): output channels for the first DIBox tap
        self.master = 10.0 ** (master_db / 20.0)
        self.board = board
        self.board.prepare(self.sr, self.block, 1)
        self._old = None                           # previous board during a preset cross-fade
        self._fade_pos = self._fade_len = 0
        self.q = queue.SimpleQueue()
        self.tap_in, self.tap_out = Tap(), Tap()    # the last ~0.4 s of what comes in / goes out (for the spectrograms)
        self.stats = Stats()
        self.last_error = None
        self.stream = None
        self.budget = self.block / self.sr

    # ---- control (any thread) ---------------------------------------------
    def submit(self, event):
        """event: a Board event tuple ("param"|"order"|"bypass"|"state", ...) or ("board", Board)."""
        self.q.put(event)

    def load_preset(self, spec):
        """Build + warm up the new board on the calling thread, then swap it in click-free."""
        new = load_board(spec, self.sr, self.block)
        warmup(new, self.block)
        self.submit(("board", new))

    # ---- audio ----------------------------------------------------------------
    def _drain(self):
        while True:
            try:
                ev = self.q.get_nowait()
            except queue.Empty:
                return
            try:
                if ev[0] == "board":
                    self._old, self.board = self.board, ev[1]
                    self._fade_pos, self._fade_len = 0, int(0.03 * self.sr)
                else:
                    self.board.apply_event(ev)
            except Exception as e:                 # a bad command must not kill the stream
                self.last_error = repr(e)
                self.stats.errors += 1

    def callback(self, indata, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        if status:
            self.stats.xruns += 1
        try:
            self._drain()
            x = indata[:, self.in_channel].astype(np.float64)[None, :]
            y = self.board.process(x)
            if self._old is not None:               # equal-power preset cross-fade
                yo = self._old.process(x)
                pos = np.minimum((self._fade_pos + np.arange(1, frames + 1)) / self._fade_len, 1.0)
                if yo.shape[0] != y.shape[0]:
                    yo = np.broadcast_to(yo[:1], y.shape) if yo.shape[0] < y.shape[0] else yo[:y.shape[0]]
                y = yo * np.cos(0.5 * np.pi * pos) + y * np.sin(0.5 * np.pi * pos)
                self._fade_pos += frames
                if self._fade_pos >= self._fade_len:
                    self._old = None
            outdata[:] = 0.0
            nout = min(y.shape[0], self.out_channels)
            outdata[:, :nout] = y[:nout].T * self.master
            if y.shape[0] == 1 and self.out_channels > 1:
                outdata[:, 1] = outdata[:, 0]
            if self.di_out is not None:
                taps = self.board.taps()
                if taps:
                    t = next(iter(taps.values()))
                    for k, ch in enumerate(self.di_out):
                        if ch < outdata.shape[1]:
                            outdata[:, ch] = t[min(k, t.shape[0] - 1)]
            np.clip(outdata, -1.0, 1.0, out=outdata)
            # TODO(YOU): feed the two taps so the interface can draw spectrograms (no allocation, no locks):
            #   self.tap_in.write(indata[:, self.in_channel])   # what comes in: the guitar, before the pedals
            #   self.tap_out.write(<mono mix of outdata's channels>)   # what goes out, after the pedals and master
            # (Tap.write takes a 1-D array.  Preallocate a scratch array in __init__ for the mono mix, e.g.
            #  np.add(outdata[:, 0], outdata[:, 1], out=scratch[:frames]); scratch *= 0.5.)
            # Do NOT raise NotImplementedError here: an exception in the callback is caught below and silences the output.
        except Exception as e:
            outdata[:] = 0.0
            self.last_error = repr(e)
            self.stats.errors += 1
        dt = time.perf_counter() - t0
        s = self.stats
        s.callbacks += 1
        s.total += dt
        s.max = max(s.max, dt)
        s.max_load = max(s.max_load, dt / (frames / self.sr))
        if dt > frames / self.sr:
            s.over_budget += 1

    def start(self):
        sd = _sd()
        nout = max(self.out_channels, (max(self.di_out) + 1) if self.di_out else 0)
        self.out_channels = nout
        warmup(self.board, self.block)
        self.stream = sd.Stream(device=(self.input_device, self.output_device), samplerate=self.sr,
                                blocksize=self.block, channels=(self.in_channels, nout), dtype="float32",
                                latency="low", callback=self.callback)
        self.stream.start()
        return self

    def stop(self):
        if self.stream is not None:
            self.stream.stop(); self.stream.close(); self.stream = None


def warmup(board, block, blocks=8):
    """Run silence through a board so JIT compilation / caches happen before the first real callback."""
    z = np.zeros((1, block))
    for _ in range(blocks):
        board.process(z)
    board.reset()


# ---- file mode: the live callback, fed from a WAV ----------------------------------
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


def _print_rows(rows):
    for r in rows:
        print(f"  {r['preset']:10s} block={r['block']:4d}  mean {r['mean_ms']:7.3f} ms  p99 {r['p99_ms']:7.3f}  max {r['max_ms']:7.3f}  "
              f"budget {r['budget_ms']:.2f} ms  load mean {r['mean_load_pct']:6.1f}%  max {r['max_load_pct']:6.1f}%  over-budget {r['over_budget']}")


def bench_compare(blocks=(128, 256), seconds=6.0, fallback_seconds=1.0):
    print(f"numba path ({seconds:.0f} s of audio per case):")
    rows = _bench_all(blocks, seconds)
    _print_rows(rows)
    print(f"pure-Python fallback, PEDALBOARD_NO_NUMBA=1 ({fallback_seconds:.0f} s of audio per case):")
    env = dict(os.environ, PEDALBOARD_NO_NUMBA="1")
    cmd = [sys.executable, "-m", "pedalboard.realtime", "--bench-json", "--bench-seconds", str(fallback_seconds),
           "--block", ",".join(map(str, blocks))]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        print(r.stderr)
        return
    _print_rows(json.loads(r.stdout.strip().splitlines()[-1]))


# ---- REPL ------------------------------------------------------------------------
HELP = """commands:
  presets                      list presets          load <name|path>   switch preset (click-free)
  list                         pedals in order        show <pedal>       parameters of a pedal
  set <pedal> <param> <value>  change a parameter     bypass <pedal> on|off
  order <p1> <p2> ...          re-route (cross-fade)  save <path>        save current board as JSON
  stats [reset]                callback load / xruns  devices            list audio devices
  master <dB>                  output gain            help / quit"""


def _val(s):
    try:
        return float(s)
    except ValueError:
        return s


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
    ap.add_argument("--di-out", default=None, help="output channels for a DIBox tap, e.g. 2,3")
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
    sd = _sd()
    sr = args.rate or int(sd.query_devices(args.output, "output")["default_samplerate"])
    board = load_board(args.preset, sr, blocks[0])
    di = tuple(int(c) for c in args.di_out.split(",")) if args.di_out else None
    host = RealtimeHost(board, sr, blocks[0], in_channel=args.in_channel, input_device=args.input,
                        output_device=args.output, master_db=args.master_db, di_out=di)
    host.start()
    print(f"running: preset={args.preset} sr={sr} block={blocks[0]} ({1e3 * blocks[0] / sr:.2f} ms/block)  -- use headphones")
    repl(host)


if __name__ == "__main__":
    main()
