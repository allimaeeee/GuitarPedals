# coursework/: my own earlier code, kept as starting points

Copied from my own assignments and the Final Composition. Function bodies are unchanged; only imports were
adjusted so each file imports on its own (`import pedalboard.coursework.<name>`). Nothing in the pedalboard
itself imports this package: these are references for the pieces I am writing.

| File | Copied from | Feeds |
| --- | --- | --- |
| `convolution.py` | Assignment 6: `task3_convolve`, `task4_convolve_fft`, `task5_convolution_reverb`, `task6_filter_via_convolution` | `pedals/cab.py` (direct block convolution + carried tail; `task3_convolve` is the test reference) |
| `karplus_strong.py` | Assignment 8: `ks_init`, `task5_ks_block`, `ks_filter`, `task6_commuted_pluck` | `dsp/delayline.py` feedback delay, `pedals/delay.py`, `dsp/biquad.py` (difference-equation loop), demos |
| `realtime_blocks.py` | Assignment 8: `task1_realtime_callback`, `task2_dezipper` (decorators removed) | `core.py`-style state across blocks, linear de-zippering, fractional (interpolated) reads |
| `lfo_tremolo.py` | `envelope.py` `osc`; Assignment 5 `tremolo_gain`; Class `pcm-06-fm` `osc` (renamed `osc_variable_rate`) | `pedals/_lfo.py`, `pedals/tremolo.py`, chorus and phaser LFOs |
| `grains_stft.py` | Assignment 7: `hann_window`, frames, grains, overlap-add, `task5_stft`, `task6_istft` | reference for `pedals/pitch.py` and `pedals/tuner.py` |
| `dft_spectrum.py` | Assignment 6: `task1_dft`, `task2_hann_window`; Assignment 5: `centroid` | `spectro.py` (windowed FFT -> power -> bands) |
| `dynamics.py` | Final Composition `dynamics.py` (`_compress_gain`, `bus_compress`, `limit`) | `pedals/gate.py`, `pedals/compressor.py` |
| `dsp_util.py` | Final Composition `dsp_util.py` (`svf_lowpass`, `polyblep_saw`, fades) | reference for `pedals/filter.py`, `pedals/wah.py` |
| `reverb_ir.py` | Final Composition `reverb_ir.py` (`make_ir`, `reverb`) | origin of `dsp/ir_synth.py` `reverb_ir` |

Known gaps in the copied code that the pedal versions must fix: `dynamics.py` restarts its smoother state on
every call and hardcodes 44100 Hz; `convolution.py` convolves a whole signal at once (a pedal sees one block at a time).
