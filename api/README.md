# Render API

A small web service around `pedalboard2`: send a recording and pedal settings, get the processed WAV back.
It is offline only (it calls `render()`), so it suits showing a recording before and after the pedals with
parameters changed over time. Live guitar stays on your own machine (`python -m pedalboard2.tui`).

## Run it locally

    source ~/Downloads/CMU/2026/"Fall 2026"/ICM/.venv/bin/activate
    pip install -r api/requirements.txt          # fastapi, uvicorn, python-multipart (the rest is already there)
    cd ~/personalprojects/GuitarPedals && PYTHONPATH=. uvicorn api.main:app --port 8000

Open http://localhost:8000/docs for an interactive page that lists and tries every endpoint.

    curl -o dry.wav "localhost:8000/demo-audio?bars=8"
    curl -o crunch.wav -F file=@dry.wav -F 'board={"preset":"crunch"}' \
         -F 'events=[{"time":4,"action":["param","od","drive",0.9]}]' localhost:8000/render

## Endpoints

| Endpoint | Returns |
|---|---|
| `GET /health` | `{"ok": true, ...}` (Render uses it as the health check) |
| `GET /pedals` | every pedal with its parameters: `name`, `default`, `min`, `max`, `unit`, `log`, `choices`. A front end can build its knobs from this. |
| `GET /presets` | the five presets (`clean`, `crunch`, `swirl`, `fuzz_lead`, `ambient`) as JSON |
| `GET /demo-audio?bars=4&bpm=110` | a dry Karplus-Strong guitar riff (WAV), to try the API with no recording |
| `POST /render` | the processed WAV (16-bit; stereo when a pedal makes it stereo) |

`POST /render` is `multipart/form-data` with these fields (all optional; with no `file` it uses the demo riff):

| Field | Meaning |
|---|---|
| `file` | WAV, FLAC or OGG, up to 60 s and 15 MB (mono or stereo; extra channels are dropped) |
| `board` | JSON: `{"preset": "crunch"}`, or `{"pedals": [{"type": "Overdrive", "name": "od", "params": {"drive": 0.5}}, ...]}`. Add `"params": {"od": {"drive": 0.9}}`, `"bypass": {"delay": true}` and `"order": ["amp", "od"]` to change starting values. |
| `events` | JSON list of `{"time": seconds, "action": [...]}`; actions are `["param", pedal, param, value]`, `["bypass", pedal, true]`, `["order", [names]]`, `["state", {...}]`. Applied at the exact sample with smoothing, so there are no clicks. |
| `tail_sec` | extra seconds appended so reverb and delay tails ring out (0-10, default 2) |
| `block` | 64, 128, 256, 512 or 1024 (default 512; the result is the same for any block size) |

Response headers: `X-Render-Seconds`, `X-Audio-Seconds`, `X-Peak` (before any safety scaling), `X-Channels`, `X-Sample-Rate`.
Errors are JSON `{"detail": "..."}` with status 400 (bad input), 413 (too long or too large) or 503 (busy).
Measured on a MacBook Air: 19 s of audio through `crunch` renders in about 2.7 s.

## Deploy on Render

1. Commit and push this repo to GitHub (`api/`, `pedalboard2/`, `demos/demo_ks_guitar.py`, `render.yaml`).
2. In https://dashboard.render.com choose **New > Blueprint**, pick the repo; it reads `render.yaml`.
   (Or **New > Web Service** and set: build `pip install -r api/requirements.txt`,
   start `uvicorn api.main:app --host 0.0.0.0 --port $PORT`, health check `/health`, env `PYTHON_VERSION=3.12.7`.)
3. Open `https://<your-service>.onrender.com/docs` to check it.

Settings (environment variables): `MAX_SECONDS` (60), `MAX_UPLOAD_MB` (15), `MAX_CONCURRENT` (1 render at a time),
`ALLOWED_ORIGINS` (`*`; set it to your front end's address once you have it).

On the free plan the service sleeps after about 15 minutes idle, so the first request takes tens of seconds
(it wakes up and compiles the numba code). Open `/health` a minute before a presentation to wake it.

## Front end (for example Lovable)

Give Lovable the service address and this description:

> Build a page with a file upload (or a "use demo riff" button), a preset dropdown, and knobs for the pedals.
> Load the pedals and their parameters from `GET /pedals` and the presets from `GET /presets`, and build a slider
> for each numeric parameter (use `min`, `max`, `unit`, and a log scale when `log` is true) and a dropdown for each
> parameter with `choices`. A "Render" button sends `POST /render` as multipart form data with `file`, `board`
> and `events`, then plays the returned WAV next to the original so the two can be compared. Let the user add
> events (a time in seconds plus a parameter change) to show a parameter changing during the recording.

Tests: `python -m pytest tests2/test_api.py`.
