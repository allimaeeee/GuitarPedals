import numpy as np
import pytest

from pedalboard.pedals import (Amp, Buffer, Cab, Chorus, Compressor, DIBox, Delay, Distortion, EQ, Filter,
                                Fuzz, Gain, Looper, NoiseGate, Octaver, Overdrive, Phaser, PitchShifter,
                                Reverb, Tremolo, Tuner, Univibe, Wah)

SR = 44100

# name -> factory returning a fresh pedal (name="p")
FACTORIES = {
    "Gain": lambda: Gain(name="p"),
    "NoiseGate": lambda: NoiseGate(name="p"),
    "Compressor": lambda: Compressor(name="p"),
    "Overdrive": lambda: Overdrive(name="p"),
    "Fuzz": lambda: Fuzz(name="p"),
    "Distortion_vintage": lambda: Distortion(name="p", mode="vintage"),
    "Distortion_modern": lambda: Distortion(name="p", mode="modern"),
    "EQ": lambda: EQ(name="p", b2_gain=6.0, ls_gain=3.0),
    "Filter": lambda: Filter(name="p", resonance=4.0),
    "Wah_manual": lambda: Wah(name="p"),
    "Wah_env": lambda: Wah(name="p", mode="envelope"),
    "Wah_lfo": lambda: Wah(name="p", mode="lfo"),
    "Delay_stereo": lambda: Delay(name="p"),
    "Delay_pingpong": lambda: Delay(name="p", pingpong="on"),
    "Delay_mono": lambda: Delay(name="p", stereo=False),
    "Chorus": lambda: Chorus(name="p"),
    "Reverb": lambda: Reverb(name="p"),
    "Cab": lambda: Cab(name="p"),
    "Amp": lambda: Amp(name="p", gain=0.7),
    "Phaser": lambda: Phaser(name="p"),
    "Phaser_8_fb": lambda: Phaser(name="p", stages="8", feedback=0.8, wave="triangle"),
    "Tremolo_sine": lambda: Tremolo(name="p"),
    "Tremolo_square": lambda: Tremolo(name="p", shape="square", spread=1.0),
    "Univibe_chorus": lambda: Univibe(name="p"),
    "Univibe_vibrato": lambda: Univibe(name="p", mode="vibrato"),
    "PitchShifter": lambda: PitchShifter(name="p"),
    "Octaver": lambda: Octaver(name="p", up=0.4),
    "Tuner": lambda: Tuner(name="p"),
    "Looper": lambda: Looper(name="p", max_seconds=4.0),
    "Buffer": lambda: Buffer(name="p"),
    "DIBox": lambda: DIBox(name="p"),
}


def make(name):
    return FACTORIES[name]()


@pytest.fixture(params=list(FACTORIES))
def pedal_name(request):
    return request.param


def guitarish(n, seed=0, sr=SR):
    """Decaying plucks + a little noise: a realistic, non-stationary test signal."""
    rng = np.random.default_rng(seed)
    t = np.arange(n) / sr
    x = np.zeros(n)
    for k, f in enumerate([110.0, 164.8, 220.0, 329.6]):
        t0 = k * n // 4
        tt = np.maximum(t - t[t0], 0)
        x += (t >= t[t0]) * 0.3 * np.exp(-4 * tt) * (np.sin(2 * np.pi * f * tt) + 0.4 * np.sin(2 * np.pi * 2 * f * tt))
    return x + 0.01 * rng.standard_normal(n)


def run_blocks(pedal, x, block, sr=SR, channels=None):
    """Process x (C,n) in blocks of ``block`` samples; returns (C_out, n)."""
    channels = x.shape[0] if channels is None else channels
    pedal.prepare(sr, max(block, 1), channels)
    outs = []
    for s in range(0, x.shape[1], block):
        outs.append(np.array(pedal.process(x[:, s:s + block])))
    return np.concatenate(outs, axis=1)


def tone_gain_db(pedal_factory, f, amp=0.1, secs=0.5, sr=SR, **params):
    """Steady-state gain (dB) of a pedal for a sine at f."""
    p = pedal_factory()
    for k, v in params.items():
        p.set_param(k, v)
    n = int(secs * sr)
    x = amp * np.sin(2 * np.pi * f * np.arange(n) / sr)[None]
    y = run_blocks(p, x, 512)
    seg = slice(n // 2, None)
    return 20 * np.log10(np.sqrt(np.mean(y[0, seg] ** 2)) / np.sqrt(np.mean(x[0, seg] ** 2)) + 1e-30)


# ---- TODO(YOU) pieces: a test that hits an unimplemented stub is SKIPPED, not failed -----------------------
import pytest  # noqa: E402


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    rep = outcome.get_result()
    if call.excinfo is not None and call.excinfo.errisinstance(NotImplementedError):
        rep.outcome = "skipped"
        rep.longrepr = (str(item.fspath), item.location[1] or 0, f"TODO(YOU): {call.excinfo.value}")
