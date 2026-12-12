# Guitar Amp + Pedalboard (Pyquist / real-time)

See `proposal.md` for the original scope and the AI-usage split (since superseded: all pieces are now implemented).

## Layout
My implementation, `pedalboard/` (same structure as the reference `pedalboard2/`):
- `pedalboard/core.py`       Pedal base class: state, smoothed params, bypass crossfade
- `pedalboard/board.py`      Board: series chain of pedals, presets, per-pedal profiling
- `pedalboard/render.py`     offline (file) rendering
- `pedalboard/realtime.py`   live audio host; the same callback code as offline
- `pedalboard/live_server.py` local control server for the web interface
- `pedalboard/tui.py`        terminal UI
- `pedalboard/spectro.py`    spectrogram helpers
- `pedalboard/dsp/`         biquad, shapers, delay line, envelope, modulation, FFT convolution, oversampling
- `pedalboard/pedals/`      the 14 pedals
- `pedalboard/presets/`     clean, crunch, swirl, fuzz_lead, ambient
- `pedalboard/coursework/`  my earlier assignment code
- `tests/`                  unit tests, including block-size invariance

## pedalboard vs pedalboard2
- `pedalboard/` is my own pedalboard implementation.
- `pedalboard2/` is a **reference pedalboard**: a separate, complete library (14 pedals, real-time host, terminal UI,
  live server) built beside mine and never imported by it. I use it as a known-good baseline to compare my
  implementation against (same presets, same `Board` / pedal API, so a preset should sound the same in both),
  and its tests live in `tests2/`. Details: `pedalboard2/README.md`.
- Most files are identical in both. Where they differ, a `DIFFERS from pedalboard/` (or `pedalboard2/`) comment marks the
  spot. Files with differences: `dsp/{biquad,delayline,modulation,shapers}.py`, `pedals/{_lfo,amp,chorus,delay,phaser}.py`,
  `live_server.py`, `realtime.py`, `spectro.py`, `tui.py`. The only behavioural difference is in `tui.py` (`pedalboard/`
  keeps a pass-through fallback for unimplemented pedals); the rest are comments, module paths or equivalent rewrites.

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt   # pyquist: install per course instructions
    pytest

## Pyquist real-time notes
(running log to send to Chris)

## Web interface (`interface/`)

A pink retro web app: a home screen asks whether to **upload a recording** or **play live**.
Upload uses the Render API (`api/`); live talks to a control server on your own computer.

Run the interface (from `interface/`, not the repo root):

    cd interface
    npx --yes bun@latest install     # first time only (`npm install` fails on this project's dependency overrides)
    npx vite dev                     # then open http://localhost:5173

To play live, also start the live server in a second terminal (use headphones):

    source ~/Downloads/CMU/2026/"Fall 2026"/ICM/.venv/bin/activate
    cd ~/personalprojects/GuitarPedals
    PYTHONPATH=. python -m pedalboard2.live_server --list-devices                       # find your input / output numbers
    PYTHONPATH=. python -m pedalboard2.live_server --input 1 --output 2 --block 128 --preset crunch
    PYTHONPATH=. python -m pedalboard2.live_server --no-audio                           # try the page without a sound card

The page must be on port 5173 (the live server's default allowed origin); for another port or a deployed URL set
`LIVE_ORIGINS=<url>` when starting the server. Live needs `pip install websockets` (in `api/requirements.txt` via
`uvicorn[standard]`) and Chrome or Firefox (Safari blocks https pages from calling localhost).
Status: live playing has been tested end to end with a real guitar (guitar → audio interface → live server → headphones).
Tests: `cd interface && npx tsc --noEmit -p . && npx vitest run`.
Endpoints and details: `pedalboard2/README.md` ("Live control server").
