# Citations

Sources for `pedalboard2/` (the pedalboard + amp library). Update this file whenever a new reference design or outside resource is used. Each pedal's docstring also names its reference.

## My own earlier coursework (15-622, Fall 2026)

Code I wrote for course assignments, reused or adapted here:

| Source | Used in | How |
| --- | --- | --- |
| Assignment 8, `ks_init` / `task5_ks_block` (block-based Karplus-Strong) | `demos/demo_ks_guitar.py` | Test-signal pluck generator |
| Assignment 8, `task6_commuted_pluck` and `samples/guitar_tap.wav` | `demos/demo_ks_guitar.py` (optional) | Body-filtered pluck |
| Assignment 6, `task4_convolve_fft` | `pedalboard2/dsp/fft_conv.py` | Starting point, extended to uniformly partitioned block-by-block convolution |
| Assignment 6, `task3_convolve` | `tests2/` | Direct-convolution reference for testing `fft_conv` |
| Final Composition, `src/reverb_ir.py` (`make_ir`, `reverb`) | `pedalboard2/dsp/ir_synth.py` `reverb_ir`, `pedalboard2/pedals/reverb.py` | Origin of the reverb IR design: exponentially decaying noise (-60 dB at the decay time), a bright-to-dark blend over time, soft onset, predelay, unit-energy normalization. The pedal version adds early reflections and three bands, and convolves block by block (partitioned convolution) instead of in one shot |
| Assignment 6, `task6_filter_via_convolution` | `pedalboard2/dsp/ir_synth.py` | Idea of truncating an IR where it falls below -60 dB |
| `envelope.py`, `osc(f_0, N, n)` | LFOs in chorus, tremolo, phaser, wah | Idea of driving an oscillator from a global sample index so blocks stay phase-continuous |
| Assignment 7, grain extraction / STFT code | `pedalboard2/pedals/pitch.py` (if used) | Possible basis for the pitch shifter |
| Assignment 5, `soundbath.ipynb` (`tremolo_gain`, `to_stereo`) | `pedalboard2/pedals/tremolo.py` (reference only) | Reference for tremolo and stereo handling |

## `pedalboard/` (the version I am writing myself)

`pedalboard/coursework/` holds copies of my own code from Assignments 5, 6, 7 and 8, `envelope.py`, the Class FM notebook, and the Final Composition (`dynamics.py`, `dsp_util.py`, `reverb_ir.py`); see `pedalboard/coursework/README.md`. The AI-drafted parts of `pedalboard/` are copied from `pedalboard2/`; the `TODO(YOU)` stubs are mine to write.

## Libraries

- **Pyquist** 0.2.5, the course audio library (`pq.Audio`, `pq.play`, `pq.helper`). Used for audio containers and the I/O bridge.
- **NumPy**, **SciPy** (`scipy.signal`, `scipy.fft`): array math, filtering, FFTs.
- **Numba**: optional JIT for per-sample feedback loops.
- **sounddevice** (PortAudio): real-time host.
- **Matplotlib**: response plots. **pytest**: tests.

## DSP references

- R. Bristow-Johnson, "Cookbook formulae for audio EQ biquad filter coefficients" (the "Audio EQ Cookbook"). EQ, filter, wah, and tone-stack biquads.
- K. Karplus and A. Strong, "Digital Synthesis of Plucked-String and Drum Timbres," *Computer Music Journal* 7(2), 1983. Test-guitar pluck.
- M. R. Schroeder, "Natural Sounding Artificial Reverberation," *JAES* 10(3), 1962; and J. Smith, "Freeverb" (public-domain algorithm, as documented in J. O. Smith's *Physical Audio Signal Processing*, CCRMA). Optional algorithmic reverb.
- J. O. Smith, *Introduction to Digital Filters*, *Physical Audio Signal Processing*, and *Spectral Audio Signal Processing*, CCRMA, https://ccrma.stanford.edu/~jos/. State-variable filter, delay-line interpolation, allpass/phaser, convolution.
- J. O. Smith, "An Allpass Approach to Digital Phasing and Flanging," *Proc. ICMC*, 1984. Phaser and Univibe-style cascaded all-pass stages.
- A. de Cheveigné and H. Kawahara, "YIN, a fundamental frequency estimator for speech and music," *JASA* 111(4), 2002. Tuner.
- U. Zölzer (ed.), *DAFX: Digital Audio Effects*, 2nd ed., Wiley, 2011. Compressor, gate, chorus, tremolo, phaser, pitch shifting (delay-line modulation with cross-faded taps), waveshaper and oversampling chapters.
- J. Pekonen, V. Välimäki et al., work on antialiased waveshaping and oversampling (e.g. "Antialiasing Oscillators in Subtractive Synthesis," *IEEE Signal Processing Magazine*, 2007), as background for oversampled clipping.
- W. G. Gardner, "Efficient Convolution without Input-Output Delay," *JAES* 43(3), 1995. Partitioned convolution.
- D. Giannoulis, M. Massberg, J. D. Reiss, "Digital Dynamic Range Compressor Design: A Tutorial and Analysis," *JAES* 60(6), 2012. Compressor gain computer and soft knee.
- A. Simper, "Linear Trapezoidal Integrated State Variable Filter" (Cytomic technical note), and V. Zavalishin, *The Art of VA Filter Design*. Zero-delay-feedback state-variable filter.
- A. V. Oppenheim and R. W. Schafer, *Discrete-Time Signal Processing*, ch. on homomorphic processing (cepstrum). Minimum-phase cabinet IR from a magnitude curve.
- J. O. Smith, *Physical Audio Signal Processing*, interpolation chapters (cubic Hermite). Fractional delay reads.
- D. Yeh and J. O. Smith, "Simulating Guitar Distortion Circuits Using Wave Digital and Nonlinear State-Space Formulations," DAFx-08. Overdrive/distortion voicing background.

## Pedal and amp design inspirations (behavior only, no circuits or code copied)

Tube-Screamer-style overdrive (mid-hump pre-EQ), Fuzz Face-style fuzz, Uni-Vibe-style phaser (uneven stages, lamp-like LFO), Cry Baby-style wah, loop-station workflow for the looper, and Fender/Marshall-style tone stacks. These inform voicing choices only.

## Audio and data

- No external IR files or samples are used; reverb and cabinet IRs are synthesized in code.
- Any sample added later (e.g. `guitar_tap.wav`) must be listed here with source and license.

## AI assistance

The library was written with Claude Code (Anthropic) at my direction. The existing `pedalboard/` scaffold and its `TODO(YOU)` pieces are separate from this package; see `proposal.md` and `milestone2.md` for the AI-usage split there.
