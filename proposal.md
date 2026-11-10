# Final Project Proposal: Software Guitar Amp with a Built-In Pedalboard

## MILESTONE ONE

## Overview

I will build a real-time software guitar amplifier and pedalboard in Python and Pyquist, running locally on an Apple Silicon Mac. It will take live audio from an electric guitar via a USB audio interface, process it with a user-configurable graph of pedals and an amp/cabinet stage, and play the result through the interface's headphone output or the laptop's built-in speakers.

The 26 named pedals are implemented as about a dozen reusable effect classes configured as presets, organized into three tiers:

- **Tier 1:** the core signal path and routing
- **Tier 2:** the remaining committed pedals
- **Tier 3:** stretch effects that may be out of scope

The project focuses on real-time, block-based DSP:

- preserving filter, delay, and oscillator state across blocks
- smoothing parameter changes
- controlling aliasing from nonlinearities
- handling devices with separate clocks
- staying within a per-block CPU budget (about 2.9 ms at a 128-sample buffer)

It draws on Chapters 4 (block-based computing), 6 (modulation), 7 (aliasing and resampling), 8 (DFT), 9 (filters), and 10 (frame-based and real-time processing).

## Steps

### Setup

1. **Real-time I/O and latency.** Use sounddevice (PortAudio/Core Audio) or Pyquist's device module with a block-based callback on arm64-native Python.
   - Support (a) the USB interface as a duplex device with headphones and (b) interface input to the built-in speakers via a Core Audio aggregate device with drift correction (ring-buffer drift compensation as fallback).
   - Measure round-trip latency with a loopback click test at 64, 128, 256, and 512 samples, and count underruns.
   - Build a file-input mode that runs the identical callback on prerecorded guitar for reproducible testing.

### Tier 1

2. **Pedalboard graph.** Implement a base Effect class (persistent state, one-pole smoothed parameters, click-free bypass crossfade) and a Pedalboard graph with series chains and split/parallel/mix nodes. Implement a live control interface, presets, a per-effect CPU profiler, and a DI/record tap ("line out") that writes dry and processed signals to WAV.
3. **Waveshaper family.** One Waveshaper class (symmetric/asymmetric clipping, pre/post-emphasis filters, gain/level) with 2-4x oversampling. Presets: buffer, low-gain overdrive, mid-gain overdrive, fuzz.
4. **Filters, gate, cabinet.**
   - A Biquad class with persistent state, configured as a parametric EQ.
   - An envelope-follower noise gate (vectorized, or numba).
   - A Convolver cab simulator using FFT overlap-add on a 256-1024 tap impulse response (freely licensed or self-measured).

### Tier 2

5. **Gain, dynamics, and modulation.**
   - Boost and volume
   - Vintage and modern distortion (new Waveshaper presets)
   - A resonant-bandpass wah and a general filter pedal
   - A compressor (threshold/ratio/attack/release/makeup)
   - Tremolo
   - A phaser (cascaded allpass stages, swept LFO, feedback)
   - A chorus (modulated delay with fractional interpolation)
6. **Time-based pedals and utilities.** A feedback delay, a Schroeder/Freeverb-style algorithmic reverb, a looper (record/overdub/play/clear), and a tuner using autocorrelation on a background thread.
7. **Amp simulator.** A composite AmpSim combining input gain, 2-3 waveshaping stages with inter-stage filtering, the tone stack, power-amp saturation, and the cab simulator, with clean/crunch/lead presets.

### Tier 3 (potentially out of scope)

8. **Stretch.** Univibe (phaser variant with staggered allpass stages and an asymmetric LFO) and a pitch shifter (crossfaded dual-delay-line first, then STFT-based if time allows).

### Evaluation and documentation

9. **Evaluation and demo.**
   - Produce aliasing spectra with and without oversampling, a block-size-invariance test, a click/discontinuity test, gate and compressor plots, phaser/chorus spectra, and CPU profiles per effect and per chain, and tune bottlenecks.
   - Record a demo of a real electric guitar through at least four presets (clean, crunch, lead, effects-heavy).
   - Write a README covering the architecture, macOS setup (microphone permission, aggregate device), the pedal list by tier, how to run it, and measured results.

## Requirements

1. Live input from a USB audio interface at 44.1 or 48 kHz runs with zero underruns over a 5-minute test in both the headphone and built-in-speaker configurations.
2. Round-trip latency is measured at four buffer sizes in each configuration. Targets are under 30 ms (headphones) and under 60 ms (speakers), and actual figures are reported whether or not targets are met.
3. Tier 1 is complete and live: buffer, noise gate, low-gain overdrive, mid-gain overdrive, fuzz, EQ, cab simulator, and parallel mixers.
4. Tier 2 is complete and live: vintage distortion, modern distortion, boost, volume, wah, filter, tremolo, compressor, chorus, phaser, delay, reverb, looper, tuner, DI/record tap, and amp simulator. At least 24 of the 26 pedals are exposed, built from at least 12 distinct effect classes.
5. The pedalboard is a graph: effect order can be changed without editing effect code, and at least one parallel route is demonstrated.
6. Every parameter can be changed live with smoothing. A moved-knob test on a sustained sine shows no audible clicks or discontinuities above the stated threshold, and the bypass is click-free.
7. All nonlinear stages use oversampling, and a spectrum plot shows aliased components reduced by a measured number of dB.
8. Effect state persists across blocks: processing a file at different block sizes yields outputs whose maximum difference is below a stated tolerance. The file-input mode renders the identical callback to WAV.
9. Per-effect and full-chain block times are reported, and a typical chain (gate, overdrive, EQ, cab, delay, reverb) averages below a stated fraction of the block duration.
10. The tuner reports open-string pitch within +/-5 cents, the looper records and overdubs at least 10 seconds, and the submission includes a demo recording with at least four presets, source code, and a README.

## Interim Milestone (November 9)

By November 9, I will have completed Steps 1-4 and Requirements 1-3 and 5-8 (Tier 1):

- Real-time I/O in both configurations with measured latency, plus the file-input mode
- The pedalboard graph with smoothed parameters, bypass, parallel routing, presets, profiling, and the DI tap
- The anti-aliased waveshaper with buffer, both overdrives, and fuzz, plus the aliasing comparison
- The EQ, noise gate, and cab simulator

If live input can't meet the latency targets in Python, I will report this at the milestone, demo with the best-performing configuration, and shift effort toward offline evaluation.

## AI Usage

I used Claude to evaluate feasibility against the course material, help decide hardware and routing, and sort the pedal list into tiers.

Going forward, I split the work by what we covered in class (details in "How the plan changes" below):

- **Code I write myself (covered in class):** the stateful block-based Effect base class, tremolo and LFO phase, RBJ biquads for the EQ, wah, and filter, convolution and the cabinet impulse response, feedback delay, chorus and the phaser's all-pass stages, basic waveshaping curves, wet/dry mixing, and an RMS-based gate or compressor. I reason through these on my own first and use AI only for review, explanation, and debugging, such as state-handling bugs across block boundaries.
- **Material I learn with AI (new to me):** oversampling and antialiasing, real-time I/O (sounddevice, aggregate devices, drift, latency measurement), the pedalboard graph, smoothing and click-free bypass, FFT overlap-add convolution at real-time block sizes, reverb structure, the tuner (autocorrelation/YIN), the looper, and the preset system, CPU profiler, test and plotting scripts, and README structure. I first try to understand the idea from the reading list and course text, then use AI to explain it, check my understanding, and review my attempt. AI may draft boilerplate and code here (for example the graph classes, callback structure, underrun logging, ring buffer, preset serialization), but I read, run, and explain everything it writes.
- **Debugging help:** I describe error messages, profiler output, and audible artifacts (clicks, zipper noise, dropouts) that I cannot decipher on my own, to get likely causes.
- **Measurements:** all measurements, plots, and recordings come from my own runs.
- **Transparency:** at the mid-point check-in I will report which classes and tools fall in each group and roughly how much of each was AI-drafted.

## Reading List (not part of proposal)

- Yeh et al., "Numerical Methods for Simulation of Guitar Distortion Circuits" (CMJ, 2008)
- Esqueda et al., "Antiderivative Antialiasing for Memoryless Nonlinearities" (IEEE SPL, 2017)
- R. Bristow-Johnson, Audio EQ Cookbook
- Dattorro, "Effect Design" (JAES, 1997)
- de Cheveigne and Kawahara, YIN (2002)

---

## PROPOSAL RESPONSE AND PLAN UPDATES

### Instructor response (Chris, verbatim)

> Hi Allison,
>
> Thanks, this looks reasonable. A few thoughts:
> If you're really planning to "write and understand the core signal-processing logic myself", this is quite an ambitious set of effect classes to implement. You should consider either:
> (1) focusing on a smaller subset of effects and carefully implement each manually, to support your learning about computer music / DSP
> (2) using AI more extensively to implement the full set of effects, to support either your creative goals or holistic learning
> Either is fine, just be honest and transparent regarding your emphasis and usage of AI at the mid point check in
> There are a number of datasets featuring paired clean (DI) / amped that you can use for modeling / evaluation. I would look into work that cites these papers to see if there are existing amp models you can quantitatively compare against
> https://zenodo.org/records/17706552
> https://zenodo.org/records/14963133
> https://zenodo.org/records/15205644
> Let me know how Pyquist does for real-time applications! I'm still thinking about the right way to incorporate real-time into the Pyquist library via sounddevice. Anything you learn may be helpful for shaping those abstractions :)
> Cheers,
> Chris

### How the plan changes

**1. Emphasis and AI usage (middle ground between options 1 and 2).** The full 26-pedal set is too much to hand-write, but I also don't want to hand the DSP over. The dividing line is what we covered in class. Where I have the course foundation, I write the code myself. Where the material is new to me, I use AI as a tutor first and a code drafter second.

- **Write myself (covered in class):** these follow directly from the course chapters, so I implement them from scratch and reason through them before asking AI anything.
  - Stateful block-based callbacks and unit-generator state across blocks (ch. 4, 10), which is the base Effect class.
  - Tremolo and LFO phase continuity (ch. 6).
  - RBJ-cookbook biquads for the EQ, wah, and filter pedal (ch. 9).
  - Convolution and the cabinet impulse response (ch. 9).
  - Feedback delay, chorus with a modulated delay line, and the all-pass stages of the phaser (ch. 13, 12).
  - Basic waveshaping transfer functions: hard clip, tanh, and wavefold (ch. 13).
  - Wet/dry mixing and an RMS-based gate or compressor (ch. 13).
- **Learn with AI (new to me):** I first try to understand the idea from the reading list (Yeh, Esqueda, Dattorro, YIN) and the course text, then ask AI to explain it, check my understanding, and review my attempt. AI may draft code here, but I have to be able to explain each line, and I test it myself.
  - Oversampling and antialiasing for nonlinearities, and the aliasing measurements.
  - Real-time I/O: PortAudio/sounddevice, Core Audio aggregate devices, clock drift, ring buffers, and latency measurement.
  - The pedalboard graph and parallel routing, click-free bypass, and parameter smoothing.
  - FFT overlap-add for the cabinet convolver at real-time block sizes.
  - Dattorro/Freeverb-style reverb structure, the tuner (autocorrelation/YIN), the looper, and a pitch shifter if I get to it.
  - The preset system, CPU profiler, plotting and test scripts, and README structure.
- **Rule for every piece of AI-drafted code:** I read it, run it, and write a short note on what it does and why. If I cannot explain it, I rewrite it until I can.
- **Reporting:** at the mid-point check-in I will list which effect classes and tools fall into each group and roughly how much of each was AI-drafted. All measurements, plots, and recordings still come from my own runs. This replaces the earlier claim that I would write all core signal-processing logic myself.

**2. Evaluation against paired DI/amped data.** In addition to the self-run measurements, I will use a paired DI/amp dataset to evaluate the AmpSim (Step 7) quantitatively: render the DI through the simulator and compare it to the recorded amp output with spectral and error metrics (for example, multi-resolution STFT loss and ESR). I will also look at work that cites these datasets for existing amp models to compare against. The three suggested datasets:
- [GOAT](https://zenodo.org/records/17706552) (ISMIR 2025): about 5.9 h of DI electric guitar with tablature annotations, plus amp-based augmentation. The page does not clearly say the augmented audio is paired per file, so I need to check the actual files. CC BY 4.0.
- [Guitar-TECHS](https://zenodo.org/records/14963133) (ICASSP 2025): DI plus amp-mic and room recordings from three guitarists. The page warns that signals may be misaligned by up to 100 ms, so I would need to time-align before comparing. CC BY 4.0.
- [EG-IPT](https://zenodo.org/records/15205644): isolated single notes, 19 techniques, 96 kHz/24-bit, recorded simultaneously as DI plus five microphones on the amp and room. This is the cleanest paired source (simultaneous capture, so alignment is easy), but it is about 24-30 GB, so I will use a subset. CC BY 4.0.

Plan: start with an EG-IPT subset (one amp mic, a few techniques) as the main reference. This is an optional extension to the Tier 1/2 work, and an amp-model comparison is only meaningful once AmpSim exists. A tone-matching comparison is also limited by the fact that I cannot know the original amp's settings, so I will report it as a similarity measure rather than an accuracy claim.

**3. Real-time Pyquist feedback.** Chris asked how Pyquist works for real-time use and is still deciding how to add real-time support via sounddevice. I will keep a running "Pyquist real-time notes" section in the README (and send it to Chris) covering: whether Pyquist unit generators can be driven from a sounddevice callback without per-block allocation, state persistence across blocks, how the measured round-trip latency and CPU headroom compare with the 2.9 ms budget at 128 samples, and where the abstractions got in the way.

### Course material

Chapter numbers follow the course book source (the `pcm` folder, git-ignored). Chapters I draw on, and the sections that matter for this project:

| Ch. | Topic | Used for |
| --- | --- | --- |
| 4 (Scores and Timbre) | "Unit generators and block-based computing", including idioms for stateful unit generators (state passed in/out, iterators, stateful objects) | Effect base class, persistent state across blocks, block-size tradeoffs |
| 6 (Modulation) | Ring modulation and tremolo, amplitude modulation, time-varying frequency (phase accumulation) | Tremolo; LFO phase continuity across blocks |
| 7 (Sampling theory) | Aliasing, quantization and decibels, resampling | Oversampling around the Waveshaper; aliasing spectra in dB |
| 8 (DFT) | Windowing, DFT/FFT | Aliasing and phaser/chorus spectra; FFT for the cabinet convolver |
| 9 (Filters) | Difference equations, convolution and the convolution theorem, impulse responses, recursive filters, filter types, RBJ cookbook biquads | EQ/Biquad, wah, cabinet impulse response, phaser all-pass sections |
| 10 (Frame-based processing) | Overlap-add; **Real-time processing** (blocks, latency, glitches, stateful callbacks) | Callback structure, latency/block-size table, overlap-add convolution, STFT pitch shifter |
| 12 (Physical models) | Circular buffers for delay lines | Delay, chorus, reverb, looper memory |
| 13 (Effects and spatial audio) | Feedback delay, comb filtering, flanging, chorus, all-pass filters, reverb, waveshaping/distortion, dynamic range compression (RMS, side-chain), wet/dry mix | Delay, chorus, phaser, reverb, Waveshaper, compressor, parallel mixer |
| 11 (Sample-based synthesis) | Sampling, sequencing, repitching by resampling and looping | Looper; possibly the simple pitch shifter. Not needed for Tier 1 |

Notes from reading the chapters:
- **Real-time model (ch. 10).** Real-time audio runs one block of B samples at a time, reading controls once per block. Latency is B / f_s, and each block must finish before the next deadline or the DAC underruns and glitches. The chapter's block-size table (B = 32-128 about 0.7-3 ms; 256-512 about 6-12 ms; 1024-2048 about 23-46 ms at 44.1 kHz) frames my latency experiment at 64/128/256/512. This is only the buffer term. My measured round-trip latency also includes input and output buffering and device latency, so I expect it to be larger than B / f_s.
- **Stateful callbacks (ch. 10, ch. 4).** The chapter models the callback as x_{k+1}, h_{k+1} = f_B(c_k, h_k). My Effect classes follow this: filter memory, delay lines, and LFO phase live in the object and carry across blocks.
- **Waveshaping (ch. 13)** introduces hard clipping, tanh soft clipping, and wavefolding, and notes hard clipping aliases. It does not cover oversampling, antiderivative antialiasing, or asymmetric/tube-style shaping, so these stay on my reading list (Yeh et al., Esqueda et al.).
- **Pitch detection and the tuner.** I found no autocorrelation or pitch-detection section in the book (ch. 14 covers statistical models; I did not read it in depth), so the tuner relies on the YIN reference.
- **Ch. 17 (real-time, forward reference).** Ch. 10 says real-time audio is revisited in more detail in a later chapter, but the folder in `pcm` (`17-horizons`) is not yet a real-time chapter, so I am relying on ch. 10.
- The CMU web book at cs.cmu.edu/~15322 uses its own numbering. Its ch. 11 is sample-based synthesis and has no real-time content.

