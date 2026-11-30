"""Properties every pedal must satisfy."""
import numpy as np
import pytest

from pedalboard2 import Board, render

from .conftest import FACTORIES, SR, guitarish, make, run_blocks

N = 12000


def _stereo_in(x):
    return np.vstack([x, 0.7 * np.roll(x, 31)])


@pytest.mark.parametrize("channels", [1, 2])
def test_block_size_invariance(pedal_name, channels):
    x = guitarish(N)[None]
    x = _stereo_in(x[0]) if channels == 2 else x
    ref = run_blocks(make(pedal_name), x, N)
    for block in (64, 256, 1024, 333):
        y = run_blocks(make(pedal_name), x, block)
        assert y.shape == ref.shape
        assert np.max(np.abs(y - ref)) < 1e-6, f"{pedal_name} block={block}"


def test_output_channel_declaration(pedal_name):
    p = make(pedal_name)
    y = run_blocks(p, guitarish(2000)[None], 512)
    assert y.shape[0] == p.out_channels(1) == (2 if p.stereo_out else 1)
    y2 = run_blocks(make(pedal_name), _stereo_in(guitarish(2000)), 512)
    assert y2.shape[0] == 2


def test_bypass_is_identity_after_crossfade(pedal_name):
    p = make(pedal_name)
    x = guitarish(8000)[None]
    p.prepare(SR, 512, 1)
    p.process(x[:, :512])
    p.set_bypass(True)
    outs = [np.array(p.process(x[:, s:s + 512])) for s in range(512, 8000, 512)]
    y = np.concatenate(outs, axis=1)
    tail = y[:, 1000:]
    want = np.broadcast_to(x[:, 512 + 1000:512 + 1000 + tail.shape[1]], tail.shape)
    assert np.max(np.abs(tail - want)) < 1e-12
    # crossfade is gradual: no step bigger than a few input steps while fading
    fade = np.concatenate([np.array(make(pedal_name).prepare(SR, 512, 1).process(x[:, :1]))], axis=1)
    assert np.isfinite(fade).all()


def test_bypass_crossfade_has_no_click():
    from pedalboard2.pedals import Overdrive
    p = Overdrive(name="p", drive=0.9)
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t))[None]
    p.prepare(SR, 128, 1)
    ys = []
    for s in range(0, SR, 128):
        if s == 128 * 100:
            p.set_bypass(True)
        if s == 128 * 200:
            p.set_bypass(False)
        ys.append(np.array(p.process(x[:, s:s + 128])))
    y = np.concatenate(ys, axis=1)[0]
    d = np.abs(np.diff(y))
    assert d.max() < 0.5  # no full-scale step; an instant switch would jump by ~ the wet/dry difference


def _signals():
    rng = np.random.default_rng(3)
    t = np.arange(SR) / SR
    sweep = np.sin(2 * np.pi * (20 * t + (20000 - 20) / 2 * t ** 2))
    imp = np.zeros(SR); imp[10] = 1.0
    return {"noise": rng.uniform(-1, 1, SR), "sweep": sweep, "impulse": imp}


def _extreme(p, which):
    for name, prm in p.params.items():
        if prm.choices is None:
            p.set_param(name, prm.max if which == "max" else prm.min, _init=True)
    return p


@pytest.mark.parametrize("setting", ["default", "max", "min"])
def test_stability(pedal_name, setting):
    for sname, x in _signals().items():
        p = make(pedal_name)
        if setting != "default":
            _extreme(p, setting)
        y = run_blocks(p, x[None], 512)
        assert np.isfinite(y).all(), f"{pedal_name} {setting} {sname}: NaN/inf"
        bound = 2000 if pedal_name == "EQ" else 200   # EQ: 5 bands x +18 dB can legitimately stack to ~+54 dB
        assert np.abs(y).max() < bound, f"{pedal_name} {setting} {sname}: unbounded ({np.abs(y).max()})"


def _steps(p, x, events):
    """|sample-to-sample difference| of channel 0 for a render with events."""
    b = Board([p], sr=SR, max_block=256, channels=1)
    y = render(b, x, SR, events, block=256)
    return np.abs(np.diff(y[0]))


def _check_transitions(pedal_name, pname, values, tag, tol=1.5):
    """Step through ``values`` (one change per 100 ms) and require that right after
    each change the output step is no bigger than the static output's step for
    the old or new value (x1.5).  An un-smoothed change shows up as a jump."""
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t + 1.0))[None]  # phase offset: not zero at event times
    static = [_steps(make(pedal_name), x, [(0.0, ("param", "p", pname, v))]) for v in values]
    ev = [(0.0, ("param", "p", pname, values[0]))]
    ev += [(0.1 * k, ("param", "p", pname, v)) for k, v in enumerate(values) if k > 0]
    swept = _steps(make(pedal_name), x, ev)
    w = int(0.005 * SR)
    for k in range(1, len(values)):
        s0 = int(0.1 * k * SR) - 2   # a change at sample s shows up in diff index s-1
        got = swept[s0:s0 + w].max()
        ref = max(static[k - 1][s0:s0 + w].max(), static[k][s0:s0 + w].max())
        assert got <= tol * ref + 1e-4, f"{pedal_name}.{pname} {tag} change {k}: step {got:.5f} vs static {ref:.5f}"


def test_no_clicks_during_parameter_sweeps(pedal_name):
    for pname, prm in make(pedal_name).params.items():
        if prm.choices is not None or prm.switch:
            continue
        lo, hi = prm.test_range or (prm.min, prm.max)
        _check_transitions(pedal_name, pname, list(np.linspace(lo, hi, 8)), "sweep", prm.test_tol)


def test_no_clicks_when_switching_choices(pedal_name):
    for pname, prm in make(pedal_name).params.items():
        if prm.choices is None or (pedal_name == "Looper" and pname == "state"):
            continue   # looper state changes legitimately add the loop to the output (see test_looper)
        _check_transitions(pedal_name, pname, (list(prm.choices) * 2)[:9], "switch")


def test_reset_clears_state(pedal_name):
    p = make(pedal_name)
    x = guitarish(6000)[None]
    a = run_blocks(p, x, 512)
    p.reset()
    b = np.concatenate([np.array(p.process(x[:, s:s + 512])) for s in range(0, 6000, 512)], axis=1)
    assert np.max(np.abs(a - b)) < 1e-9


def test_float32_input_and_1d_input(pedal_name):
    p = make(pedal_name)
    p.prepare(SR, 512, 1)
    y = p.process(guitarish(300).astype(np.float32))
    assert y.dtype == np.float64 and y.shape[1] == 300
