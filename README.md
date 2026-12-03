# Guitar Amp + Pedalboard (Pyquist / real-time)

See `proposal.md` for scope and the AI-usage split.

## Layout
- `pedalboard/effect.py`    Effect base: state, smoothed params, bypass crossfade [AI]
- `pedalboard/graph.py`     Series / Parallel graph + per-node profiler [AI]
- `pedalboard/waveshaper.py` curves [YOU], oversampling [AI]
- `pedalboard/biquad.py`    RBJ coefficients [YOU]
- `pedalboard/gate.py`      envelope gate [YOU]
- `pedalboard/cabinet.py`   convolution [YOU], FFT-OLA later [AI]
- `pedalboard/runner.py`    live + file modes, same callback [AI]
- `tests/`                  block-size invariance (skips until your TODOs are done)

## Setup
    python3 -m venv .venv && source .venv/bin/activate
    pip install -r requirements.txt   # pyquist: install per course instructions
    pytest

Find all your work: `grep -rn "TODO(YOU" pedalboard tests`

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
Tests: `cd interface && npx tsc --noEmit -p . && npx vitest run`.
Endpoints and details: `pedalboard2/README.md` ("Live control server").
