# pedalboard: guitar amp + pedalboard library

> **Status: this package mirrors `pedalboard2/`. All the former `TODO(YOU)` stubs are now implemented (written with Claude's help, in the style of my coursework code); the table below lists what they were.**
> Everything else (core, board, render, realtime host, terminal UI, presets, oversampling, FFT convolution,
> IR synthesis, reverb, pitch shifter, octaver, tuner, looper, DI box, gain, wah, filter, buffer, EQ, amp, overdrive,
> fuzz, distortion, univibe) is copied from `pedalboard2/` and works as soon as the stubs it depends on are written.

## The pieces that were `TODO(YOU)` stubs

| File | Stub | Starting point in `coursework/` |
| --- | --- | --- |
| `dsp/biquad.py` | `rbj()` (the RBJ cookbook coefficients) | `karplus_strong.py` `ks_filter` (same per-sample difference equation) |
| `dsp/shapers.py` | `soft_tanh`, `asym_tanh`, `diode_soft`, `hard_clip` | none (short) |
| `dsp/delayline.py` | `modulated_delay_kernel`, `feedback_delay_kernel` | `karplus_strong.py` (`ks_filter`, `task5_ks_block`) |
| `dsp/modulation.py` | `allpass_coeff`, `allpass_cascade_kernel` | `karplus_strong.py` `ks_filter` |
| `pedals/_lfo.py` | `LFO.advance`, `wave` | `lfo_tremolo.py` |
| `pedals/gate.py` | `NoiseGate` envelope logic | `dynamics.py` `_compress_gain` |
| `pedals/compressor.py` | `Compressor` (RMS detector, soft knee, attack/release) | `dynamics.py` `bus_compress` |
| `pedals/tremolo.py` | `Tremolo` | `lfo_tremolo.py` `tremolo_gain`, `osc` |
| `pedals/delay.py` | `Delay` (feedback delay) | `karplus_strong.py` |
| `pedals/chorus.py` | `Chorus` (modulated delay) | `lfo_tremolo.py`, `realtime_blocks.py` |
| `pedals/phaser.py` | `Phaser` (all-pass stages) | `lfo_tremolo.py` |
| `realtime.py` (spectrogram taps) | two lines in `RealtimeHost.callback` that feed `tap_in` / `tap_out` (marked `TODO(YOU)`) | `spectro.Tap` |
| `tui.py` (spectrogram view) | `Browser.tick` and `Browser._spectrum_lines` behind the `v` key (the key, colours and loop are provided) | `spectro.py` |
| `spectro.py` | `Spectrogram.column`, `push`, `grid`, `row_freqs`, `offline_spectrogram` (`Tap` and the helpers are provided) | `grains_stft.py`, `dft_spectrum.py` |
| `pedals/cab.py` | `Cab` direct block convolution with a carried tail | `convolution.py` |

Stubs raise `NotImplementedError("TODO(YOU): ...")`. The tests in `tests/` skip (not fail) whatever hits a stub,
and the terminal UI shows "NOT WRITTEN YET" for that pedal and passes the audio through, so you can build
up one piece at a time. `coursework/README.md` lists what each copied piece of earlier coursework is for.
The reference implementations are in `pedalboard2/`; read them after your own attempt.

## What works before and after

| Needs | Pedals that stay silent/blocked until it is written |
| --- | --- |
| `rbj()` | EQ, Buffer, Amp, Overdrive, Fuzz, Distortion |
| `dsp/shapers.py` | Overdrive, Fuzz, Distortion, Amp |
| `pedals/_lfo.py` and `allpass_*` | Phaser, Univibe |
| their own stub | NoiseGate, Compressor, Tremolo, Delay, Chorus, Phaser, Cab |

Working already: Gain, Filter, Wah (manual and envelope modes), Reverb, PitchShifter, Octaver, Tuner, Looper, DI Box.
Run the tests with `python -m pytest tests` (set `PYTHONPATH=.`).

Block-based, stateful, sample-rate-agnostic DSP in Python/numpy (numba optional).
The same code renders a composition offline (sample-accurate automation) and is
meant to run in a real-time callback later.  It lives beside the older
`pedalboard/` scaffold and does not touch it.

Status: **Tiers 1, 2 and 3 complete**, including the real-time host (see "Real-time" below).

## Setup / run

    # venv used for this project (has pyquist, numpy, scipy, sounddevice, matplotlib, pytest, numba)
    source "~/Downloads/CMU/2026/Fall 2026/ICM/.venv/bin/activate"
    python -m pytest tests2 -q                      # ~1 min
    PYTHONPATH=.:demos python demos/demo_ks_guitar.py   # demos/out/{dry,clean,crunch,funk_wah,fuzz_lead,ambient}.wav
    PYTHONPATH=.:demos python demos/demo_reroute.py     # demos/out/reroute*.wav
    PYTHONPATH=.:demos python demos/plot_responses.py   # demos/out/responses.png  (--show to open a window)
    PYTHONPATH=.:demos python demos/demo_tier2_3.py     # phaser/tremolo/univibe/pitch/octaver/looper/DI WAVs + tuner printout
    python demos/make_presets.py                         # regenerate pedalboard/presets/*.json

`PEDALBOARD_NO_NUMBA=1` forces the pure-Python path (identical output, much slower for per-sample loops).

## Run modes: pick one

All modes run the same `Board` / pedal code, so a preset sounds the same in each.

| Mode | When to use it | Command |
|---|---|---|
| **Offline render** | final composition; sample-accurate automation | Python API: `render(board, audio, sr, events)` (see API below) |
| **File through the live callback** | test the real-time path with no hardware; reproducible load numbers | `python -m pedalboard.realtime --file in.wav --preset crunch --block 128 --out out.wav` |
| **Benchmark** | CPU load per preset, numba vs fallback | `python -m pedalboard.realtime --bench --block 128,256` (`--bench-compare` for numba vs pure Python) |
| **Live** | real guitar through an audio interface | `python -m pedalboard.realtime --preset clean --input N --output M --block 128` |

To switch between them, just run a different command: nothing is saved between runs except what you `save` or put in a preset JSON.
A preset made in one mode (`Board.save(...)`, the REPL's `save`, or `demos/make_presets.py`) loads in all of them
(`--preset name` for files in `pedalboard/presets/`, or `--preset path/to/file.json`).

Always run from the project folder **with the project venv** (the commands below chain everything in one line because
each `!`-prefixed or separate shell forgets `source ...activate`):

    cd ~/personalprojects/GuitarPedals && source ~/Downloads/CMU/2026/"Fall 2026"/ICM/.venv/bin/activate && python -m pedalboard.realtime --list-devices

## Connecting for live use

    guitar --> interface input 1 (switch to INST / Hi-Z) --USB--> Mac --> interface headphone out --> headphones

1. **Plug in** the USB audio interface, then plug the guitar into **input 1** (use the *INST*/Hi-Z setting, not *LINE*) and
   **headphones into the interface's headphone jack**.  Use headphones: guitar -> speakers -> pickups is a feedback loop.
2. **Set levels:** raise the interface's gain until the guitar peaks around -12 dBFS on its meter without clipping.  Turn
   off the interface's own "direct monitor" or the dry guitar will be heard twice.
3. **macOS setup (once):** open *Audio MIDI Setup*, select the interface, and set its format to **48000 Hz** (or note
   its rate; the host uses the output device's rate, override with `--rate`).  The first run asks for microphone
   permission for your terminal app: allow it (System Settings -> Privacy & Security -> Microphone).
4. **Find the device numbers:** `--list-devices` prints `index name in=N out=M rate`.  Pick your interface's input
   index and output index (usually the same device appears once for input and once for output; some show both
   `in` and `out` on one line, in which case use that number for both).
5. **Start:** `--input N --output M --block 128`.  The guitar is read from the interface's first input; use
   `--in-channel 1` if it is plugged into input 2.  The host prints `running: ...` and gives a `pedalboard>` prompt.
6. **Check health:** type `stats`.  `mean-load` and `max-load` are percentages of the per-block time budget
   (block / sample rate: 128 @ 48 kHz = 2.67 ms); `over-budget` should be 0 and `xruns` should stay at 0
   (a few at start-up are normal; type `stats reset`, play for a minute, then `stats` again).
   If it drops out, restart with `--block 256` (or 512).

Tips and gotchas
* **Use one device for input and output** (the interface).  Mixing devices (e.g. MacBook mic in, Bluetooth out) works for
  a smoke test but has separate clocks, adds hundreds of ms of delay, and causes xruns.  Bluetooth headphones are not
  suitable for playing.
* **Interface without a headphone jack** (or you want the laptop speakers): create an *Aggregate Device* in Audio MIDI Setup
  combining the interface input and the output you want, tick *Drift Correction* on the output, and select that aggregate
  device.  Expect more latency and use speakers at very low volume or not at all.
* `sounddevice is not installed in this Python`: you are not in the project venv; use the chained command above.
* The REPL needs a real terminal window (it reads the keyboard); it quits immediately if started from a shell that
  gives it no input.
* A **DI/line-out** tap can go to extra output channels: add a `DIBox` to the preset and pass `--di-out 2,3` (needs an
  output device with 4+ channels).  Output is hard-clipped at +-1 as a safety; `master <dB>` trims the level.

## Switching modes while playing

*Presets and routing* (typed at the `pedalboard>` prompt; all changes are click-free):

| Command | Effect |
|---|---|
| `presets` / `load crunch` | list presets / switch to another (30 ms cross-fade) |
| `list` | show pedals in signal order (bypassed ones are marked) |
| `bypass reverb on` / `bypass reverb off` | toggle a pedal (10 ms fade) |
| `order amp od cab delay reverb` | re-route the chain (20 ms equal-power cross-fade); list every pedal name once |
| `show amp` | list a pedal's parameters with ranges and current values |
| `set amp gain 0.8` | change a parameter (smoothed) |
| `save mine.json` | write the current board to a preset file |
| `master -6` | output gain in dB |
| `stats`, `devices`, `help`, `quit` | status, device list, help, exit |

*Modes inside pedals* are ordinary parameters set with `set <pedal> <param> <value>` (offline: a `("param", ...)` event);
changing one cross-fades old and new behaviour, so there is no click:

| Pedal | Parameter | Values |
|---|---|---|
| `Distortion` | `mode` | `vintage`, `modern` |
| `Wah` | `mode` | `manual` (use `pedal`), `envelope` (auto-wah), `lfo`; `sync` `on` + `bpm`/`division` for tempo sync |
| `Filter` | `mode` | `lowpass`, `bandpass`, `highpass`, `notch` |
| `Compressor` | `detector` | `rms`, `peak` |
| `Delay` | `pingpong`, `sync`, `division` | `off`/`on`; tempo-synced note value (`1/8d`, `1/4`, ...) |
| `Cab` | `voicing` | `4x12`, `2x12`, `1x12`, `direct` |
| `Phaser` / `Tremolo` / `Univibe` | `stages`, `shape`, `mode` | e.g. `set trem shape square`, `set uv mode vibrato` |
| `Looper` | `state` | `record`, `play`, `overdub`, `stop`, `clear` (applies on the exact sample; set `quantize` to `beat`/`bar`) |

Example session: `load crunch`, `set od drive 0.8`, `bypass delay on`, `set wah mode envelope`,
`order wah od amp cab`, `save my_tone.json`.

## Terminal interface (arrow keys)

    cd ~/personalprojects/GuitarPedals && source ~/Downloads/CMU/2026/"Fall 2026"/ICM/.venv/bin/activate && python -m pedalboard.tui

Run it in a normal Terminal window (it needs a keyboard).  It opens on a **connect screen** with the hardware
instructions and your input/output devices, then the **pedal browser**:

| Key | Action |
|---|---|
| **Left / Right** | previous / next pedal: cycles through all 23 effects; the big name in the middle is what you hear |
| **l** or **Enter** | choose the pedal from a list (Up/Down, type a letter to jump, Enter to pick, Esc to cancel) |
| Up / Down | select a parameter; **+ / -** change it (`[` / `]` = 5x steps); **r** reset it |
| **b** | bypass the pedal |
| **m** | switch between *single pedal* (only the chosen effect) and *preset board* (a whole chain, Left/Right move along it) |
| **p** | choose a preset (loads its chain, board mode) |
| **c** | back to the connect screen (change devices, restart audio) |
| **q** | quit |

Connect screen: **i** choose the input device, **o** the output device, **n** the guitar's input channel,
**Enter** start audio, **d** browse silently without audio, **Esc** back.  `--no-audio` skips the connect screen
(handy to explore pedals with no sound card); `--input N --output M --block 128 --preset crunch --start Reverb` preselect things.
Changing pedal or preset builds the new chain off the audio thread and cross-fades (30 ms), so switching never clicks.
The status line shows `AUDIO: LIVE`, the callback load and xruns.

## API

```python
from pedalboard import Board, Parallel, render, process_pq
from pedalboard.pedals import Overdrive, Amp, Cab, Delay, Reverb

board = Board([Overdrive(name="od", drive=0.5), Amp(name="amp", cab="off"), Cab(name="cab"), Delay(name="dly"), Reverb(name="verb")],
              sr=44100, channels=1)
y = render(board, x, 44100, events=[
    (2.0, ("param", "od", "drive", 0.9)),              # smoothed, applied at the exact sample
    (4.0, ("order", ["amp", "od", "cab", "dly", "verb"])),   # equal-power cross-fade of old/new chain
    (6.0, ("bypass", "dly", True)),                    # 10 ms cross-fade
    (8.0, ("state", {"params": {"amp": {"gain": 0.9}}, "bypass": {"verb": False}})),
])                                                      # -> float32 (channels_out, n)
out = process_pq(board, pq_audio, events=[...])         # pq.Audio in, pq.Audio out
board.save("my.json"); Board.load("my.json")           # JSON presets
```

* Audio is `(channels, n)` float64 internally; float32 at the I/O boundary. `pq.Audio` is `(n, channels)` float32, so the bridge transposes.
* `Pedal`: `params` (each a `Param`: value/min/max/default/unit/smoothing_ms), `bypass`, `prepare(sr, max_block, channels)`, `reset()`, `process(x)`, `set_param(name, value)`.
* Continuous params are one-pole smoothed (closed form per block, so block splits change nothing).
  *Switch* params (choices such as `mode`, or structural ones such as reverb `decay_s`) cross-fade between a shadow copy of the pedal with the old setting and the live one (30 ms).
* Every pedal is block-size invariant (tested with 64/256/1024/333-sample blocks, error < 1e-6; in practice exactly 0).
* `process` returns a view into the pedal's buffer, valid until the next call; it never modifies its input.
* Mono-in -> stereo-out pedals declare `stereo_out = True` (Chorus, Reverb; Delay with `stereo=True`).
* `Parallel(branches=[[...], [...]], mix=[...])` sits in a chain (empty branch = dry path); branch gains are smoothed params `mix0, mix1, ...`.

## Tier 1 pedals (one file each in `pedalboard/pedals/`; each docstring explains the DSP)

| Pedal | DSP technique |
|---|---|
| `Gain` | smoothed dB gain |
| `NoiseGate` | peak follower + hysteresis + hold + attack/release |
| `Compressor` | feed-forward RMS/peak detector, quadratic soft knee, attack/release on dB gain reduction, makeup, parallel mix |
| `Overdrive` | pre-EQ (mid hump) -> asymmetric tanh, 2x oversampled -> DC block -> tone LP |
| `Fuzz` | high gain -> gate/starve expander -> bias -> hard asymmetric clip, 2x oversampled |
| `Distortion` | vintage (soft clip + tanh) / modern (3 stages, mid scoop) multi-stage clipping, 2x oversampled |
| `EQ` | 5 RBJ biquads (shelf, 3 peaks, shelf), per-sample coefficients while automating |
| `Filter` | TPT state-variable filter, LP/BP/HP/notch, log-smoothed cutoff, Q up to 30 |
| `Wah` | resonant SVF band-pass; centre from manual pedal / envelope follower / tempo-synced LFO |
| `Delay` | Hermite fractional delay, LP + saturator in the feedback loop, tempo sync, ping-pong |
| `Chorus` | modulated short delays, quadrature LFOs for stereo spread |
| `Reverb` | convolution with an IR synthesised in code (multi-band decaying stereo noise), zero-latency partitioned FFT convolution |
| `Cab` | minimum-phase IR synthesised from an EQ curve (4x12 / 2x12 / 1x12 / direct), partitioned convolution |
| `Amp` | input gain -> tone stack -> 2-stage oversampled preamp -> power-amp sag + saturation -> presence -> built-in cabinet (`cab` = 4x12/2x12/1x12/direct/off, default 4x12; set `off` when a separate `Cab` follows) -> master |

## Tier 2 and 3 pedals

| Pedal | DSP technique |
|---|---|
| `Phaser` | 2-8 cascaded first-order all-pass stages swept by an LFO (sine/triangle, Hz or tempo-synced), feedback, wet/dry notches |
| `Tremolo` | amplitude modulation: sine / triangle / soft-edged square, tempo sync, stereo spread (auto-pan) |
| `Univibe` | 4 all-pass stages with uneven frequencies + lamp-like asymmetric LFO, chorus / vibrato modes |
| `PitchShifter` | delay-line (Doppler) shifter: sawtooth-swept delay, two taps cross-faded sin^2/cos^2, Hermite reads |
| `Octaver` | two shifter voices (-1 / +1 octave) + dry |
| `Tuner` | YIN pitch detection (FFT difference function, cumulative-mean normalisation, parabolic interpolation) -> note + cents; passes audio or mutes |
| `Looper` | record / overdub / play / stop / clear state machine on the exact sample; start/end quantised to beats or bars; 2 ms seam fade; overdub feedback |
| `Buffer` | DC-blocking high-pass + gentle high shelf (HF restore) + optional tanh warmth |
| `DIBox` | passes audio through and publishes a tap (`board.taps()`, `render(..., return_taps=True)`) for a clean DI / re-amping or a second output |

Notes: the pitch shifter is a time-domain design, so it flutters on low notes with short windows and smears with long
ones (`window_ms`); at `semitones=0` the two taps form a fixed comb, so bypass it instead of using 0 st.  The tuner reads
`.note`, `.cents`, `.frequency`, `.confidence` (or `.info()`).  Drive the looper with
`("param", "lp", "state", "record" | "play" | "overdub" | "stop" | "clear")`.

Building blocks in `pedalboard/dsp/`: `biquad`, `svf`, `delayline`, `oversample` (polyphase 2x), `envelope`, `fft_conv`, `ir_synth`, `shapers`, `modulation` (all-pass cascade, pitch shifter).

## Real-time (`pedalboard/realtime.py`)

    python -m pedalboard.realtime --list-devices
    python -m pedalboard.realtime --preset crunch --input 1 --output 2 --block 128 [--in-channel 0] [--di-out 2,3]
    python -m pedalboard.realtime --bench --block 128,256       # callback load, no audio hardware
    python -m pedalboard.realtime --bench-compare --block 128   # numba vs pure-Python fallback

Mono guitar in, stereo out, 128-256 sample blocks.  The callback only drains a control queue and calls `board.process`
(the same `Board` as offline); the REPL (`help`, `load`, `set <pedal> <param> <value>`, `bypass`, `order`, `show`,
`stats`, `save`, `master`) pushes events onto that queue.  Preset loads are built and JIT-warmed on the control thread, then
swapped in with a 30 ms equal-power cross-fade; the output is hard-clipped to +-1 as a safety.  Use headphones.
Callback logic is tested without hardware (`tests2/test_realtime.py`).  **Not yet tried with a real audio interface.**

Measured callback load (MacBook Air, 48 kHz, block 128 = 2.67 ms budget, 4 s of guitar-like audio per case):

| preset | numba mean load | numba max | pure-Python fallback mean load |
|---|---|---|---|
| clean | 29% | 540% (one 14 ms outlier) | 76% |
| crunch | 28% | 43% | 83% |
| funk_wah | 17% | 26% | 62% |
| fuzz_lead | 31% | 62% | 80% |
| ambient | 48% | 86% | 131% (over budget) |

numba is about 2-3x faster per block.  The fallback keeps most presets inside the budget on average (biquads use
`scipy.signal.lfilter`; per-sample loops are plain Python), but `ambient` exceeds it and its max load is worse.  Both paths
show rare outliers (a few ms to ~15 ms; OS scheduling / GC), which is the real-time risk of running Python.

## Known limitations

* Oversampled pedals add ~23 samples (0.5 ms) of latency (linear-phase FIR).  Dry/wet mixing around them is not phase-aligned.
* Changing a *switch* parameter deep-copies the pedal for the cross-fade (fine offline and in a control thread; do it off the audio thread in real time).
* The amp tone stack is three independent filters, not an interacting passive stack.
* Reverb is the heaviest pedal (~9 s per 100 s of stereo).
* `Looper` allocates `max_seconds` of audio per channel (20 s default, ~14 MB mono at 44.1 kHz) and `set_order` deep-copies it.
* `PitchShifter` is not transparent at 0 semitones (fixed two-tap comb); bypass it.
* `Delay` fractional reads below 3 samples use stale neighbours (documented in `dsp/delayline.py`).

## Live control server (`pedalboard/live_server.py`)

A small HTTP / WebSocket door in front of `RealtimeHost.submit`, so a web page can turn the knobs while the audio
stays on your own sound card (no network in the audio path, so latency is just the block size).

    PYTHONPATH=. python -m pedalboard.live_server --list-devices
    PYTHONPATH=. python -m pedalboard.live_server --input 1 --output 2 --block 128 --preset crunch --port 8001
    PYTHONPATH=. python -m pedalboard.live_server --no-audio     # control surface only, to try the UI without a sound card

Endpoints under `/live`: `health`, `status` (callback load), `board`, `presets`, `pedals` (everything you can add), `POST preset | param | bypass | add | remove | order`, a
WebSocket `/live/ws` for smooth knob dragging, and a WebSocket `/live/spectrum` that streams the input and output
spectrum (20 frames a second) for the page's two live spectrograms.  WebSockets need `pip install websockets`
(`uvicorn[standard]` in `api/requirements.txt` includes it); the server warns at startup if it is missing.  It binds to 127.0.0.1 only (there is no login) and allows the UI's dev
origins (`LIVE_ORIGINS` env var, comma separated, to change them).  The UI's "Play live" panel (`interface/`) uses it;
set `VITE_LIVE_URL` if it is not on port 8001.  Tests: `tests/test_live_server.py`.

