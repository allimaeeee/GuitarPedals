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
