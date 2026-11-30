# Milestone 2: Progress Report

*Drafted from the state of the repo. Items in [brackets] are for me to fill in or correct with what I have actually done and measured.*

## Progress Reflection

I am behind the November 9 interim milestone. The software architecture is in place, but the hands-on parts are not finished, and no live-audio measurements exist yet. What exists is a scaffold: the stateful `Effect` base class, the pedalboard graph, the oversampled waveshaper, and a runner that uses the same code path for live and file input. A block-size invariance test checks the stateful behavior, but it currently skips every effect, because the pieces I committed to writing myself are still stubs (`soft_clip`/`hard_clip`/`asym_clip`, `rbj_coeffs`, the gate's envelope logic, and the cabinet's block convolution).

The scaffold gives me a place to put each piece, but none of the Tier 1 requirements is demonstrated yet. [Add: how much time I have actually spent, and what has been slower than expected.]

## Steps / Requirements Completed

| Step / Requirement | Status |
| --- | --- |
| Step 1: real-time I/O, latency, file mode | **Partial.** The duplex callback, underrun counting, per-block timing, and file-input mode are written but untested on hardware. No latency measurements at 64/128/256/512, and no aggregate-device or drift handling. |
| Step 2: Effect base, graph, smoothing, bypass | **Mostly written, partly verified.** Smoothed parameters, bypass crossfade, `Series`/`Parallel`, and a per-node timer exist. Not yet tested: the click test on a moved knob and the parallel route. Not yet built: live control interface, presets on disk, WAV DI tap. |
| Step 3: waveshaper with oversampling | **Partial.** Stateful 4x oversampling and DC blocking work and are block-size invariant with `tanh` substituted in. My own transfer curves are not written. No aliasing comparison plot yet. |
| Step 4: EQ, gate, cabinet | **Not started.** Stubs only: `rbj_coeffs`, the gate, and cabinet convolution (the FFT overlap-add version is also not written). |
| Req. 1 (zero underruns, 5 min) | Not done. |
| Req. 2 (latency at four buffer sizes) | Not done. |
| Req. 3 (Tier 1 live) | Not done. |
| Req. 5 (graph reorderable, one parallel route) | Code exists; demonstration pending. |
| Req. 6 (smoothing, click-free) | Mechanism exists; test pending. |
| Req. 7 (oversampling, dB reduction) | Mechanism exists; measurement pending. |
| Req. 8 (block-size invariance, file mode) | Test harness exists and the waveshaper passes with a stand-in curve; other effects pending my code. |

This does not match the plan for November 9, which had Steps 1-4 and Requirements 1-3 and 5-8 complete.

## AI Usage Report (as promised for the check-in)

- **AI-drafted (the "learn with AI" group):** `Effect` smoothing and bypass, `Series`/`Parallel` and the profiler timing, the oversampling wrapper and DC blocker in `Waveshaper`, the live/file runner, and the block-invariance test. That is roughly all of the code written so far. [Add what I have read, run, and written notes on.]
- **Written by me (the "covered in class" group):** none yet. These are still stubs marked `TODO(YOU)`: transfer curves, RBJ biquad coefficients, gate envelope logic, and cabinet convolution.

## Steps / Requirements Adjustments

1. **Reorder the remaining work.** Write my own pieces first (soft clip, RBJ coefficients, gate, direct convolution), since the tests are already waiting on them. Then run hardware experiments.
2. **Do latency and I/O next, before more effects.** The proposal's fallback applies: if Python can't meet the latency targets, I report the measured numbers and shift effort toward offline evaluation using file mode.
3. **Defer or cut as needed.** The built-in-speaker path with an aggregate device is the riskiest I/O item, so I will do the headphone configuration first and treat speakers as a stretch. FFT overlap-add for the cabinet is only done if my direct convolution proves too slow in the profiler. The paired DI/amp dataset comparison stays optional, and Tier 3 (univibe, pitch shifter) is dropped.
4. **Tier 2 scope.** Given the delay, I expect to deliver Tier 1 fully, then a subset of Tier 2 rather than 24 of 26 pedals. I will pick the subset after Tier 1 is done. [Fill in a target date and which pedals.]
5. **Requirements still stand** for 1-3 and 5-8, with new deadlines of [dates].
