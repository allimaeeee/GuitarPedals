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
  WS   /live/ws               the same two commands as JSON messages, for dragging a knob smoothly:
                              {"type": "param", "pedal": ..., "param": ..., "value": ...} / {"type": "bypass", ...}
                              each is answered {"ok": true} or {"ok": false, "error": "..."}

Values are checked against the pedal's own range (numbers are clamped, choices must be one of ``choices``).
"""
import argparse
import os
import sys
import threading

import numpy as np
from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from . import pedals as _pedals  # noqa: F401  (registers every pedal class)
from .board import Parallel
from .realtime import RealtimeHost, list_devices, list_presets, load_board, warmup

DEFAULT_ORIGINS = "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://localhost:8080"


def _plain(v):
    """JSON-safe copy of a parameter value (numpy scalars -> python)."""
    if isinstance(v, (np.generic,)):
        return v.item()
    return v


def _param_dict(p):
    return {"name": p.name, "value": _plain(p.value), "default": _plain(p.default),
            "min": None if p.min is None else float(p.min), "max": None if p.max is None else float(p.max),
            "unit": p.unit, "log": bool(p.log),
            **({"choices": [_plain(c) for c in p.choices]} if p.choices is not None else {})}


def _pedal_dict(p):
    d = {"name": p.name, "type": type(p).__name__, "bypass": bool(p.bypass),
         "params": [_param_dict(q) for q in p.params.values()]}
    if isinstance(p, Parallel):
        d["branches"] = [[_pedal_dict(c) for c in branch] for branch in p.branches]
    return d


class ParamIn(BaseModel):
    pedal: str
    param: str
    value: float | str | bool


class BypassIn(BaseModel):
    pedal: str
    bypass: bool


class PresetIn(BaseModel):
    name: str


class LiveControl:
    """Validates browser commands and hands them to the host.  ``board`` is the board the page is looking at."""

    def __init__(self, host, preset="clean"):
        self.host, self.preset, self.board = host, preset, host.board
        self.lock = threading.Lock()              # serialises preset swaps; knob changes need no lock (queue)

    @property
    def audio(self):
        return self.host.stream is not None

    def _send(self, event):
        if self.audio:
            self.host.submit(event)               # applied at the start of the next audio callback
        else:
            self.board.apply_event(event)         # no stream running: nothing else touches the board

    def _pedal(self, name):
        p = self.board.find(name)
        if p is None:
            raise KeyError(f"no pedal named {name!r}; pedals: {self.board.names}")
        return p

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

    def set_bypass(self, pedal, flag):
        self._pedal(pedal)
        self._send(("bypass", pedal, bool(flag)))

    def load_preset(self, name):
        if name not in list_presets():
            raise KeyError(f"no preset {name!r}; presets: {list_presets()}")
        with self.lock:
            new = load_board(name, self.host.sr, self.host.block)
            warmup(new, self.host.block)
            if self.audio:
                self.host.submit(("board", new))   # cross-faded in by the callback
            else:
                self.host.board = new
            self.board, self.preset = new, name

    def board_json(self):
        return {"preset": self.preset, "pedals": [_pedal_dict(p) for p in self.board.pedals]}

    def status(self):
        s, h = self.host.stats, self.host
        n = max(s.callbacks, 1)
        return {"audio": self.audio, "sr": h.sr, "block": h.block, "budget_ms": 1e3 * h.budget,
                "callbacks": s.callbacks, "mean_load_pct": 100 * s.total / n / h.budget,
                "max_load_pct": 100 * s.max_load, "over_budget": s.over_budget, "xruns": s.xruns,
                "errors": s.errors, "last_error": h.last_error}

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


def create_app(host, preset="clean", origins=None):
    ctl = LiveControl(host, preset)
    app = FastAPI(title="pedalboard2 live control", version="1.0")
    origins = origins if origins is not None else [o.strip() for o in
                                                   os.getenv("LIVE_ORIGINS", DEFAULT_ORIGINS).split(",") if o.strip()]
    app.add_middleware(CORSMiddleware, allow_origins=origins, allow_methods=["*"], allow_headers=["*"],
                       allow_private_network=True)     # Chrome's preflight for an https page calling localhost
    app.state.control = ctl

    def bad(e):
        code = 404 if isinstance(e, KeyError) else 422
        return HTTPException(code, str(e.args[0] if isinstance(e, KeyError) and e.args else e))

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

    @app.websocket("/live/ws")
    async def ws(sock: WebSocket):
        await sock.accept()
        try:
            while True:
                await sock.send_json(ctl.handle(await sock.receive_json()))
        except WebSocketDisconnect:
            pass

    return app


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
