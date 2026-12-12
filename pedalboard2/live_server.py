"""Local control server for the real-time host: a web page turns the knobs, the audio never leaves this computer.

The guitar goes sound card -> ``RealtimeHost`` (PortAudio callback) -> sound card, exactly as in ``realtime.py``.
This module only adds a small HTTP / WebSocket door in front of ``RealtimeHost.submit`` so a browser can send
parameter changes.  Only those tiny control messages cross the network (localhost), so playing latency is the
block size and nothing else.  The web page itself can be hosted anywhere (or run with ``bun run dev``): a browser
may call ``http://localhost`` even from an https page (Chrome / Firefox; Safari blocks it).

Run (USE HEADPHONES):
    python -m pedalboard2.live_server --list-devices
    python -m pedalboard2.live_server --input 1 --output 2 --block 128 --preset crunch --port 8001
    python -m pedalboard2.live_server --no-audio          # control surface only, no sound card (for trying the UI)

Endpoints (all under /live, JSON)
  GET  /live/health           {"ok", "audio", "sr", "block", "preset"}
  GET  /live/status           callback load: callbacks, mean/max load %, over_budget, xruns, errors, last_error
  GET  /live/board            the pedals now running: name, type, bypass, params with min/max/unit/log/choices/value
  GET  /live/presets          preset names
  POST /live/preset           {"name": "crunch"}                          build, warm up, cross-fade in (30 ms)
  POST /live/param            {"pedal": "od", "param": "drive", "value": 0.7}
  POST /live/bypass           {"pedal": "delay", "bypass": true}
  GET  /live/pedals           every pedal you can add (type, summary, parameters with min/max/unit/log/choices)
  POST /live/add              {"type": "Reverb", "index": 2}  (index optional: default end)  -> new board
  POST /live/remove           {"pedal": "delay"}                                                -> new board
  POST /live/order            {"order": ["amp", "od"]}        a permutation of the current pedal names
  WS   /live/ws               the same two commands as JSON messages, for dragging a knob smoothly:
                              {"type": "param", "pedal": ..., "param": ..., "value": ...} / {"type": "bypass", ...}
                              each is answered {"ok": true} or {"ok": false, "error": "..."}
  WS   /live/spectrum         20 times a second: {"type": "frame", "in": [64 dB], "out": [64 dB]}, the band levels of the
                              guitar going in and of what comes out, after one {"type": "info", "freqs": [Hz of each band,
                              low to high], "floor_db", "ceil_db", "interval_ms"}.  Same maths and dB scale as the
                              terminal spectrograms (spectro.py).  If the spectrum code is not written yet:
                              {"type": "error", "error": "..."} and the socket closes.

Adding / removing rebuilds the board from its current settings (delay and reverb tails restart) and cross-fades it
in like a preset swap; reordering uses the board's own click-free re-order.
Values are checked against the pedal's own range (numbers are clamped, choices must be one of ``choices``).
"""
import argparse
import asyncio
import os
import sys
import threading

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import pedals as _pedals  # noqa: F401  (registers every pedal class)
from .board import Board, Parallel
from .core import REGISTRY
from .realtime import RealtimeHost, list_devices, list_presets, load_board, warmup
from .spectro import Spectrogram

# Seconds between spectrum frames sent to the page (20 per second).
SPECTRUM_INTERVAL_S = 0.05
# Web pages allowed to call this server (CORS). Override with the LIVE_ORIGINS environment variable.
DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080"


# numpy numbers are not JSON serialisable; convert them to plain Python numbers.
def _plain(v):
    """JSON-safe copy of a parameter value (numpy scalars -> python)."""
    if isinstance(v, (np.generic,)):
        return v.item()
    return v


# Describe a parameter for the web UI: current value, default, range, unit, log scale, choices.
def _param_dict(p):
    return {"name": p.name, "value": _plain(p.value), "default": _plain(p.default),
            "min": None if p.min is None else float(p.min), "max": None if p.max is None else float(p.max),
            "unit": p.unit, "log": bool(p.log),
            **({"choices": [_plain(c) for c in p.choices]} if p.choices is not None else {})}


# Describe a pedal (and any Parallel branches) as nested dicts for the page to draw knobs from.
def _pedal_dict(p):
    d = {"name": p.name, "type": type(p).__name__, "bypass": bool(p.bypass),
         "params": [_param_dict(q) for q in p.params.values()]}
    if isinstance(p, Parallel):
        d["branches"] = [[_pedal_dict(c) for c in branch] for branch in p.branches]
    return d


# Request bodies: pydantic validates their shape before any handler runs.
class ParamIn(BaseModel):
    pedal: str
    param: str
    value: float | str | bool


class BypassIn(BaseModel):
    pedal: str
    bypass: bool


class PresetIn(BaseModel):
    name: str


class AddIn(BaseModel):
    type: str
    index: int | None = None


class RemoveIn(BaseModel):
    pedal: str


class OrderIn(BaseModel):
    order: list[str]


# List every pedal type with default params and a one-line summary (the first line of its module docstring).
def pedal_catalogue():
    """Every pedal type that can be added, with its parameters (the live board's own Param objects at their defaults)."""
    out = []
    for name, cls in sorted(REGISTRY.items()):
        if name == "Parallel":
            continue
        try:
            p = cls(name="p")
        except Exception:                      # a stub that is not written yet
            continue
        doc = (sys.modules[cls.__module__].__doc__ or "").strip().splitlines()
        out.append({"type": name, "summary": doc[0] if doc else name,
                    "params": [_param_dict(q) for q in p.params.values()]})
    return out


# All pedal names including those nested in Parallel branches.
def _all_names(board):
    from .board import _walk
    return [p.name for p in _walk(board.pedals)]


# The logic behind the endpoints, independent of HTTP so it can be tested directly.
class LiveControl:
    """Validates browser commands and hands them to the host.  ``board`` is the board the page is looking at."""

    def __init__(self, host, preset="clean"):
        self.host, self.preset, self.board = host, preset, host.board
        # Preset/board swaps are slow (build + warm-up), so only one runs at a time.
        self.lock = threading.Lock()              # serialises preset swaps; knob changes need no lock (queue)

    @property
    # True when a real audio stream is running.
    def audio(self):
        return self.host.stream is not None

    # With a stream, queue the event for the audio thread; without one, apply it directly (nothing else is using the board).
    def _send(self, event):
        if self.audio:
            self.host.submit(event)               # applied at the start of the next audio callback
        else:
            self.board.apply_event(event)         # no stream running: nothing else touches the board

    # Look up a pedal by name or raise a helpful KeyError.
    def _pedal(self, name):
        p = self.board.find(name)
        if p is None:
            raise KeyError(f"no pedal named {name!r}; pedals: {self.board.names}")
        return p

    # Validate the parameter and value (numbers clamped, choices checked) before queuing the change.
    def set_param(self, pedal, param, value):
        p = self._pedal(pedal)
        if param not in p.params:
            raise KeyError(f"{pedal!r} has no parameter {param!r}; parameters: {list(p.params)}")
        prm = p.params[param]
        if prm.choices is None and (isinstance(value, bool) or not isinstance(value, (int, float))):
            raise ValueError(f"{param}: expected a number")
        value = prm.coerce(value)                 # clamps numbers, rejects a choice that is not allowed
        self._send(("param", pedal, param, value))
        return _plain(value)

    # Turn a pedal on or off.
    def set_bypass(self, pedal, flag):
        self._pedal(pedal)
        self._send(("bypass", pedal, bool(flag)))

    # Warm up the new board off the audio thread, then hand it to the callback for a cross-faded swap.
    def _install(self, new, preset):
        """Warm up ``new`` and swap it in (cross-faded by the callback).  Caller holds the lock."""
        warmup(new, self.host.block)
        if self.audio:
            self.host.submit(("board", new))
        else:
            self.host.board = new
        self.board, self.preset = new, preset

    # Swap in a bundled preset.
    def load_preset(self, name):
        if name not in list_presets():
            raise KeyError(f"no preset {name!r}; presets: {list_presets()}")
        with self.lock:
            self._install(load_board(name, self.host.sr, self.host.block), name)

    # Rebuild the board from a modified dict (used by add and remove).
    def _rebuild(self, d):
        with self.lock:
            self._install(Board.from_dict(d, sr=self.host.sr, max_block=self.host.block, channels=1), "")

    # Choose an unused name (type, type2, type3 ...), insert the new pedal at the index, and rebuild.
    def add_pedal(self, type_, index=None):
        if type_ == "Parallel" or type_ not in REGISTRY:
            raise KeyError(f"no pedal type {type_!r}; types: {[t['type'] for t in pedal_catalogue()]}")
        names = set(_all_names(self.board))
        base, name, k = type_.lower(), type_.lower(), 2
        while name in names:
            name, k = f"{base}{k}", k + 1
        d = self.board.to_dict()
        i = len(d["pedals"]) if index is None else max(0, min(int(index), len(d["pedals"])))
        d["pedals"].insert(i, {"type": type_, "name": name})
        self._rebuild(d)
        return name

    # Only top-level pedals can be removed.
    def remove_pedal(self, name):
        self._pedal(name)
        d = self.board.to_dict()
        keep = [p for p in d["pedals"] if p["name"] != name]
        if len(keep) == len(d["pedals"]):
            raise ValueError(f"{name!r} is inside a Parallel block; only top-level pedals can be removed")
        d["pedals"] = keep
        self._rebuild(d)

    # Re-route using the board's own click-free reorder.
    def set_order(self, order):
        if sorted(order) != sorted(self.board.names):
            raise ValueError(f"order must be a permutation of {self.board.names}")
        self._send(("order", list(order)))

    # Everything the page needs to draw the current board.
    def board_json(self):
        return {"preset": self.preset, "pedals": [_pedal_dict(p) for p in self.board.pedals]}

    # Audio callback health numbers (load, xruns, errors) for the page's status display.
    def status(self):
        s, h = self.host.stats, self.host
        n = max(s.callbacks, 1)
        return {"audio": self.audio, "sr": h.sr, "block": h.block, "budget_ms": 1e3 * h.budget,
                "callbacks": s.callbacks, "mean_load_pct": 100 * s.total / n / h.budget,
                "max_load_pct": 100 * s.max_load, "over_budget": s.over_budget, "xruns": s.xruns,
                "errors": s.errors, "last_error": h.last_error}

    # Sent once per spectrum connection: band centre frequencies and the dB scale.
    def spectrum_info(self, spec):
        return {"type": "info", "bands": spec.BANDS, "freqs": [round(float(f), 1) for f in spec.centers],
                "floor_db": spec.floor_db, "ceil_db": spec.ceil_db, "interval_ms": int(SPECTRUM_INTERVAL_S * 1000)}

    # One frame: band levels of the audio going in and of what comes out.
    def spectrum_frame(self, spec):
        """Band levels (dB) of the last ``nfft`` samples of the input tap and of the output tap."""
        a = spec.column(self.host.tap_in.latest(spec.nfft))
        b = spec.column(self.host.tap_out.latest(spec.nfft))
        return {"type": "frame", "in": np.round(a, 1).tolist(), "out": np.round(b, 1).tolist()}

    # Process one WebSocket message and build the reply; errors are reported, not raised.
    def handle(self, msg):
        """One WebSocket message -> reply dict."""
        try:
            kind = msg.get("type")
            if kind == "param":
                return {"ok": True, "value": self.set_param(msg["pedal"], msg["param"], msg["value"])}
            if kind == "bypass":
                self.set_bypass(msg["pedal"], msg["bypass"])
                return {"ok": True}
            raise ValueError(f"unknown message type {kind!r}")
        except (KeyError, ValueError, TypeError) as e:
            return {"ok": False, "error": str(e.args[0] if isinstance(e, KeyError) and e.args else e)}


# Build the FastAPI app. CORS is limited to the allowed origins; allow_private_network lets an https page call localhost in Chrome.
def create_app(host, preset="clean", origins=None):
    ctl = LiveControl(host, preset)
    # DIFFERS from pedalboard/: only the module path (pedalboard.live_server) and the app title; the endpoints are the same.
    app = FastAPI(title="pedalboard2 live control", version="1.0")
    origins = origins if origins is not None else [o.strip() for o in
                                                   os.getenv("LIVE_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"],
                       allow_private_network=True)     # Chrome's preflight for an https page calling localhost
    app.state.control = ctl

    # Map errors to HTTP codes: unknown name -> 404, bad value -> 422.
    def bad(e):
        code = 404 if isinstance(e, KeyError) else 422
        return HTTPException(code, str(e.args[0] if isinstance(e, KeyError) and e.args else e))

    # Plain HTTP endpoints. They return the new board layout after anything that changes it.
    @app.get("/live/health")
    def health():
        return {"ok": True, "audio": ctl.audio, "sr": host.sr, "block": host.block, "preset": ctl.preset}

    @app.get("/live/status")
    def status():
        return ctl.status()

    @app.get("/live/board")
    def board():
        return ctl.board_json()

    @app.get("/live/presets")
    def presets():
        return {"presets": list_presets(), "current": ctl.preset}

    @app.post("/live/preset")
    def preset_(body: PresetIn):
        try:
            ctl.load_preset(body.name)
        except (KeyError, ValueError, FileNotFoundError) as e:
            raise bad(e)
        return ctl.board_json()

    @app.get("/live/pedals")
    def pedals():
        return {"pedals": pedal_catalogue()}

    @app.post("/live/add")
    def add(body: AddIn):
        try:
            ctl.add_pedal(body.type, body.index)
        except (KeyError, ValueError) as e:
            raise bad(e)
        return ctl.board_json()

    @app.post("/live/remove")
    def remove(body: RemoveIn):
        try:
            ctl.remove_pedal(body.pedal)
        except (KeyError, ValueError) as e:
            raise bad(e)
        return ctl.board_json()

    @app.post("/live/order")
    def order(body: OrderIn):
        try:
            ctl.set_order(body.order)
        except ValueError as e:
            raise bad(e)
        return {"ok": True, "order": body.order}

    @app.post("/live/param")
    def param(body: ParamIn):
        try:
            return {"ok": True, "value": ctl.set_param(body.pedal, body.param, body.value)}
        except (KeyError, ValueError) as e:
            raise bad(e)

    @app.post("/live/bypass")
    def bypass(body: BypassIn):
        try:
            ctl.set_bypass(body.pedal, body.bypass)
        except KeyError as e:
            raise bad(e)
        return {"ok": True}

    # WebSocket for knob dragging: much lower overhead than one POST per movement.
    @app.websocket("/live/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        try:
            while True:
                await sock.send_json(ctl.handle(await sock.receive_json()))
        except WebSocketDisconnect:
            pass

    # WebSocket that streams spectrum frames at a fixed rate until the page disconnects.
    @app.websocket("/live/spectrum")
    async def spectrum(sock: WebSocket):
        await sock.accept()
        spec = Spectrogram(host.sr)
        try:
            await sock.send_json(ctl.spectrum_info(spec))
            while True:
                try:
                    frame = ctl.spectrum_frame(spec)
                except NotImplementedError as e:          # the spectrum code is not available
                    await sock.send_json({"type": "error", "error": str(e)})
                    await sock.close()
                    return
                await sock.send_json(frame)
                await asyncio.sleep(SPECTRUM_INTERVAL_S)
        except WebSocketDisconnect:
            pass

    return app


# Create the audio host: no sound card with --no-audio, otherwise open the devices (default sample rate = the output's).
def build_host(args):
    if args.no_audio:
        sr = args.rate or 48000
        return RealtimeHost(load_board(args.preset, sr, args.block), sr, args.block, in_channel=args.in_channel,
                            master_db=args.master_db)
    from .realtime import _sd
    sd = _sd()
    sr = args.rate or int(sd.query_devices(args.output, "output")["default_samplerate"])
    host = RealtimeHost(load_board(args.preset, sr, args.block), sr, args.block, in_channel=args.in_channel,
                        input_device=args.input, output_device=args.output, master_db=args.master_db)
    return host.start()


# Command-line entry point; checks for uvicorn / websockets, then serves on localhost only (there is no login).
def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--list-devices", action="store_true")
    ap.add_argument("--input", type=int, default=None, help="input device index")
    ap.add_argument("--output", type=int, default=None, help="output device index")
    ap.add_argument("--in-channel", type=int, default=0, help="which input channel the guitar is on (0 = input 1)")
    ap.add_argument("--rate", type=int, default=None, help="sample rate (default: output device's)")
    ap.add_argument("--block", type=int, default=128, help="block size (128-256 typical)")
    ap.add_argument("--preset", default="clean")
    ap.add_argument("--master-db", type=float, default=0.0)
    ap.add_argument("--no-audio", action="store_true", help="control surface only: no sound card is opened")
    ap.add_argument("--host", default="127.0.0.1", help="bind address (keep 127.0.0.1: there is no login)")
    ap.add_argument("--port", type=int, default=8001)
    args = ap.parse_args(argv)
    if args.list_devices:
        print(list_devices()); return
    try:
        import uvicorn
    except ImportError:
        sys.exit("uvicorn is not installed: pip install -r api/requirements.txt")
    try:
        import websockets  # noqa: F401
    except ImportError:
        try:
            import wsproto  # noqa: F401
        except ImportError:
            print("WARNING: no WebSocket library installed, so the web page falls back to slower POST requests and the "
                  "spectrograms will not show.  Fix: pip install websockets   (or: pip install -r api/requirements.txt)",
                  file=sys.stderr)
    host = build_host(args)
    app = create_app(host, args.preset)
    print(f"live control on http://{args.host}:{args.port}/live/health  preset={args.preset} sr={host.sr} "
          f"block={host.block} ({1e3 * host.block / host.sr:.2f} ms/block){'  [no audio]' if args.no_audio else '  -- use headphones'}")
    try:
        uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    finally:
        host.stop()


if __name__ == "__main__":
    main()
