"""HTTP API around pedalboard2: send a recording and settings, get the processed WAV back.

Offline only (it calls ``render``): a server cannot hear your guitar, so live playing stays on your own
machine (``python -m pedalboard2.tui``).  Intended use: a web front end (e.g. one built with Lovable) calls
these endpoints to show a recording before and after the pedals, with parameters changed over time.

Endpoints
  GET  /health        liveness check
  GET  /pedals        every pedal with its parameters (name, default, min, max, unit, log, choices)
  GET  /presets       the JSON presets
  GET  /demo-audio    a dry Karplus-Strong guitar riff (WAV) to try the API without a recording
  POST /render-with-spectrograms   same inputs, JSON back: the WAV (base64) plus original and processed
                      spectrograms computed by the same code as the terminal interface
  POST /render        multipart: file (WAV, optional), board (JSON), events (JSON), tail_sec, block
                      -> processed WAV (16-bit), timing in the X-* response headers

``board`` (JSON string; default {"preset": "clean"}):
  {"preset": "crunch"}                                       a preset as saved in pedalboard2/presets
  {"preset": "crunch", "params": {"od": {"drive": 0.9}},     ...with starting values changed
   "bypass": {"delay": true}, "order": ["od", "amp"]}
  {"pedals": [{"type": "Overdrive", "name": "od", "params": {"drive": 0.5}}, {"type": "Amp", "name": "amp"}]}

``events`` (JSON list, applied at the exact sample, smoothed so there are no clicks):
  [{"time": 2.0, "action": ["param", "od", "drive", 0.9]},
   {"time": 4.0, "action": ["order", ["amp", "od"]]},
   {"time": 6.0, "action": ["bypass", "delay", true]}]
"""
import base64
import io
import json
import os
import sys
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "demos"))

from pedalboard2 import Board, render  # noqa: E402
from pedalboard2 import pedals as _pedals  # noqa: E402,F401  (registers every pedal class)
from pedalboard2.core import REGISTRY  # noqa: E402
from pedalboard2.spectro import offline_spectrogram  # noqa: E402

PRESET_DIR = ROOT / "pedalboard2" / "presets"
MAX_SECONDS = float(os.getenv("MAX_SECONDS", "60"))          # longest recording accepted
MAX_BYTES = int(os.getenv("MAX_UPLOAD_MB", "15")) * 1024 * 1024
MAX_EVENTS = 500
SLOTS = threading.BoundedSemaphore(int(os.getenv("MAX_CONCURRENT", "1")))   # renders are CPU/RAM heavy
ORIGINS = [o.strip() for o in os.getenv("ALLOWED_ORIGINS", "*").split(",") if o.strip()]

app = FastAPI(title="pedalboard2 render API", version="1.0")
app.add_middleware(CORSMiddleware, allow_origins=ORIGINS, allow_methods=["*"], allow_headers=["*"],
                   expose_headers=["X-Render-Seconds", "X-Audio-Seconds", "X-Peak", "X-Channels", "X-Sample-Rate"])


# ---- catalogue ---------------------------------------------------------------------------------------------
def _pedal_catalogue():
    out = []
    for name, cls in sorted(REGISTRY.items()):
        if name == "Parallel":
            continue
        p = cls(name="p")
        doc = (sys.modules[cls.__module__].__doc__ or "").strip().splitlines()
        out.append({
            "type": name,
            "summary": doc[0] if doc else name,
            "stereo_out": bool(getattr(p, "stereo_out", False)),
            "params": [{"name": k, "default": v.default, "min": v.min, "max": v.max, "unit": v.unit,
                        "log": bool(v.log), "choices": v.choices} for k, v in p.params.items()],
        })
    return out


def _presets():
    return {f.stem: json.loads(f.read_text()) for f in sorted(PRESET_DIR.glob("*.json"))}


CATALOGUE = _pedal_catalogue()
PRESETS = _presets()


@app.get("/health")
def health():
    return {"ok": True, "pedals": len(CATALOGUE), "presets": list(PRESETS), "max_seconds": MAX_SECONDS}


@app.get("/pedals")
def pedals():
    return CATALOGUE


@app.get("/presets")
def presets():
    return PRESETS


# ---- helpers -----------------------------------------------------------------------------------------------
def _wav_response(y, sr, headers):
    """y: float (channels, n) -> 16-bit WAV bytes.  Scales down only if it would clip."""
    peak = float(np.abs(y).max()) if y.size else 0.0
    if peak > 0.99:
        y = y * (0.9 / peak)
    buf = io.BytesIO()
    sf.write(buf, np.ascontiguousarray(y.T), sr, format="WAV", subtype="PCM_16")
    h = {"X-Peak": f"{min(peak, 99.0):.3f}", "X-Channels": str(y.shape[0]), "X-Sample-Rate": str(sr),
         "Content-Disposition": 'inline; filename="rendered.wav"', **headers}
    return Response(buf.getvalue(), media_type="audio/wav", headers=h)


def _load_json(text, what, default):
    if text is None or not text.strip():
        return default
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise HTTPException(400, f"{what} is not valid JSON: {e}")


def build_board(spec, sr, channels):
    """Board from a spec dict (see module docstring).  Raises HTTPException(400) on bad input."""
    if not isinstance(spec, dict):
        raise HTTPException(400, "board must be a JSON object")
    try:
        if "pedals" in spec:
            board = Board.from_dict({"version": 1, "pedals": spec["pedals"]}, sr=sr, channels=channels)
        else:
            name = spec.get("preset", "clean")
            if name not in PRESETS:
                raise HTTPException(400, f"unknown preset {name!r}; have {sorted(PRESETS)}")
            board = Board.from_dict(PRESETS[name], sr=sr, channels=channels)
        for ped, params in (spec.get("params") or {}).items():
            target = board.find(ped)
            for k, v in params.items():
                target.set_param(k, v, _init=True)
        for ped, flag in (spec.get("bypass") or {}).items():
            board.find(ped).bypass = bool(flag)
        if spec.get("order"):                                  # starting order (no cross-fade: nothing is playing yet)
            order = list(spec["order"])
            if sorted(order) != sorted(board.names):
                raise ValueError(f"order must be a permutation of {board.names}")
            by = {p.name: p for p in board.pedals}
            board.pedals = [by[n] for n in order]
        return board
    except HTTPException:
        raise
    except (KeyError, ValueError, TypeError, AttributeError) as e:
        raise HTTPException(400, f"bad board spec: {e!r}")


def parse_events(items, duration):
    if not isinstance(items, list):
        raise HTTPException(400, "events must be a JSON list")
    if len(items) > MAX_EVENTS:
        raise HTTPException(400, f"at most {MAX_EVENTS} events")
    evs = []
    for it in items:
        try:
            t, action = (it["time"], it["action"]) if isinstance(it, dict) else (it[0], it[1])
            t = float(t)
            if t < 0 or t > duration or not isinstance(action, (list, tuple)) or not action:
                raise ValueError
            evs.append((t, tuple(action)))
        except (KeyError, IndexError, TypeError, ValueError):
            raise HTTPException(400, f"bad event {it!r}: need {{'time': seconds within the audio, 'action': [...]}}")
    return evs


def _read_audio(data):
    try:
        x, sr = sf.read(io.BytesIO(data), always_2d=True, dtype="float64")
    except Exception as e:                                    # unreadable / unsupported file
        raise HTTPException(400, f"could not read the audio file (use WAV, FLAC or OGG): {e}")
    if x.shape[0] == 0:
        raise HTTPException(400, "the audio file is empty")
    if not 8000 <= sr <= 96000:
        raise HTTPException(400, f"sample rate {sr} Hz not supported (8000-96000)")
    if x.shape[0] / sr > MAX_SECONDS:
        raise HTTPException(413, f"recording is {x.shape[0] / sr:.0f} s; the limit is {MAX_SECONDS:.0f} s")
    return np.ascontiguousarray(x[:, :2].T), int(sr)          # (channels<=2, n)


def _demo_riff(bars=4, bpm=110.0):
    from demo_ks_guitar import SR, riff
    return riff(SR, bpm, bars)[None, :], SR


@app.get("/demo-audio")
def demo_audio(bars: int = 4, bpm: float = 110.0):
    x, sr = _demo_riff(max(1, min(bars, 8)), max(40.0, min(bpm, 220.0)))
    return _wav_response(x, sr, {})


# ---- render ------------------------------------------------------------------------------------------------
def _run_render(file, board, events, tail_sec, block):
    """Shared by both render endpoints -> (x, y, sr, duration, seconds_taken)."""
    if file is not None:
        data = file.file.read(MAX_BYTES + 1)
        if len(data) > MAX_BYTES:
            raise HTTPException(413, f"upload larger than {MAX_BYTES // 1024 // 1024} MB")
        x, sr = _read_audio(data)
    else:
        x, sr = _demo_riff()
    if not 0.0 <= tail_sec <= 10.0:
        raise HTTPException(400, "tail_sec must be between 0 and 10")
    if block not in (64, 128, 256, 512, 1024):
        raise HTTPException(400, "block must be one of 64, 128, 256, 512, 1024")
    duration = x.shape[1] / sr
    spec = _load_json(board, "board", {"preset": "clean"})
    evs = parse_events(_load_json(events, "events", []), duration)
    b = build_board(spec, sr, x.shape[0])
    if not SLOTS.acquire(timeout=120):
        raise HTTPException(503, "busy: another render is running, try again in a moment")
    try:
        t0 = time.perf_counter()
        try:
            y = render(b, x, sr, evs, block=block, tail_sec=tail_sec)
        except (KeyError, ValueError, TypeError, AttributeError) as e:     # e.g. an event naming an unknown pedal/param
            raise HTTPException(400, f"render failed: {e!r}")
        took = time.perf_counter() - t0
    finally:
        SLOTS.release()
    return x, np.asarray(y, dtype=np.float64), sr, duration, took


@app.post("/render")
def render_endpoint(file: UploadFile | None = File(None), board: str = Form(None), events: str = Form(None),
                    tail_sec: float = Form(2.0), block: int = Form(512)):
    """Process ``file`` (or the built-in demo riff when omitted) through the board; see the module docstring."""
    x, y, sr, duration, took = _run_render(file, board, events, tail_sec, block)
    return _wav_response(y, sr, {"X-Render-Seconds": f"{took:.2f}", "X-Audio-Seconds": f"{duration:.2f}"})


@app.post("/render-with-spectrograms")
def render_with_spectrograms(file: UploadFile | None = File(None), board: str = Form(None), events: str = Form(None),
                             tail_sec: float = Form(2.0), block: int = Form(512), hop_seconds: float = Form(0.1)):
    """Like /render, but returns JSON:
    {"sample_rate", "channels", "duration", "render_seconds", "peak", "scaled_by", "wav_base64",
     "spectrograms": {"db_range": [-100, -10], "freqs_hz": [64 centres, ascending],
                      "original": {"times": [...], "db": [band][frame]}, "processed": {same}}}
    Both spectrograms use the same scale (whole dBFS; a full-scale sine reads 0), so equal colours mean equal levels.
    The processed one is computed from the returned WAV, so it matches what is heard."""
    if not 0.02 <= hop_seconds <= 1.0:
        raise HTTPException(400, "hop_seconds must be between 0.02 and 1")
    x, y, sr, duration, took = _run_render(file, board, events, tail_sec, block)
    peak = float(np.abs(y).max()) if y.size else 0.0
    scaled_by = 0.9 / peak if peak > 0.99 else 1.0
    y = y * scaled_by
    buf = io.BytesIO()
    sf.write(buf, np.ascontiguousarray(y.T), sr, format="WAV", subtype="PCM_16")
    return {"sample_rate": sr, "channels": int(y.shape[0]), "duration": round(y.shape[1] / sr, 3),
            "render_seconds": round(took, 2), "peak": round(min(peak, 99.0), 3), "scaled_by": round(scaled_by, 4),
            "wav_base64": base64.b64encode(buf.getvalue()).decode("ascii"),
            "spectrograms": {"db_range": [-100, -10],
                             "freqs_hz": offline_spectrogram(x[:, :int(sr * 0.1)], sr, hop_seconds)["freqs_hz"],
                             "original": _spec_json(x, sr, hop_seconds), "processed": _spec_json(y, sr, hop_seconds)}}


def _spec_json(a, sr, hop):
    d = offline_spectrogram(a, sr, hop)
    return {"times": d["times"], "db": d["db"]}
