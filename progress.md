# Progress (updated 2026-12-02)

Venv: `~/Downloads/CMU/2026/Fall 2026/ICM/.venv`. Run things with `PYTHONPATH=.` and the venv active.
Tests: `python -m pytest tests2 -q` (357 pass, `pedalboard2/` + API). `python -m pytest tests -q` (206 pass, 288 skip until my TODO(YOU) pieces exist).

## Done
- `pedalboard2/` (AI-built, 14 pedals): Gain, Overdrive, Fuzz, Distortion, Amp (built-in `cab`), Delay, Chorus, Phaser, Univibe, Reverb, PitchShifter, Octaver, Tuner, Looper. Presets: clean, crunch, swirl, fuzz_lead, ambient.
- Terminal UI (`python -m pedalboard2.tui`), arrow keys; **`v` shows two live spectrograms** (input vs output, same dB scale).
- Render API (`api/`, `render.yaml`): `/health /pedals /presets /demo-audio`, `POST /render`, `POST /render-with-spectrograms` (WAV base64 + original/processed spectrogram data). Deployed at https://pedalboard.onrender.com (not re-verified since the last change).
- `pedalboard/` (mine) mirrors `pedalboard2/` with `TODO(YOU)` stubs, `coursework/` copies of my earlier code, tests that skip on stubs.
- `citations.md` updated (incl. `reverb_ir.py`).
- Everything committed and pushed to `main` (`8835c66`).

## Blockers / unresolved
- **No sound from the Scarlett Solo.** Never confirmed whether the test beep was audible. If yes: app or device selection (check the TUI status line: `AUDIO: LIVE`, input level). If no: headphone knob/jack, direct monitor, macOS output device, mic permission for the terminal.
- Render service not checked after the new endpoint (free tier cold-starts; set `PYTHON_VERSION=3.12.7`).
- `ALLOWED_ORIGINS` is still `*` on the API; set it once the front-end address is known.
- Looper `state` is awkward to change from the keyboard.

## Next steps
1. Plug in the guitar, run the TUI, press `v`, play: check the spectrograms react.
2. Confirm Render redeployed; test `/render-with-spectrograms`; paste the spectrogram prompt section into Lovable.
3. Write my own pieces in `pedalboard/` (see `pedalboard/README.md` tables and `pedalboard/coursework/README.md`): the DSP stubs, pedals, and `spectro.py` (`column`, `push`, `grid`, `row_freqs`, `offline_spectrogram`), the two tap lines in `realtime.py`, and `Browser.tick` / `_spectrum_lines` in `tui.py`. Compare with `pedalboard2/` afterwards.
4. Record the demo clips for the presentation (terminal with guitar + website with an uploaded clip).
5. Decide about the unreviewed additions below.

## Questions
- Did you hear the beep from the Scarlett? What does the TUI status line say?
- GitHub Pages page (`docs/index.html`) or Lovable for the web front end?
- Trim `pedalboard/` to the same 14 pedals (it still lists the removed ones)?
- Add Looper keyboard shortcuts?

## Unreviewed
- `pedalboard*/live_server.py` + tests (HTTP/WebSocket control of the live host) and the `interface/` folder (untracked, a web UI) appeared outside my edits. The server files and READMEs are committed; I have not read or tested them.
