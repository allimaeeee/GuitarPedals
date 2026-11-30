import json

import numpy as np
import pytest

from pedalboard2 import Board, Parallel, process_pq, render
from pedalboard2.pedals import (Amp, Cab, Chorus, Compressor, Delay, Distortion, EQ, Filter, Gain,
                                NoiseGate, Overdrive, Reverb, Wah)

from .conftest import SR, guitarish


def chain():
    return [NoiseGate(name="gate"), Compressor(name="comp"), Overdrive(name="od", drive=0.7),
            EQ(name="eq", b2_gain=4.0), Delay(name="delay", mix=0.2), Reverb(name="verb", mix=0.2)]


def test_set_order_has_no_discontinuity():
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t + 1.0))[None]
    b = Board([Overdrive(name="od", drive=0.9), Filter(name="lp", mode="lowpass", cutoff=800.0, resonance=3.0)],
              sr=SR, max_block=256, channels=1)
    steady_a = render(b, x, SR, [], block=256)
    steady_b = render(b, x, SR, [(0.0, ("order", ["lp", "od"], 1.0))], block=256)
    ref = max(np.abs(np.diff(steady_a)).max(), np.abs(np.diff(steady_b)).max())
    for t_sw in (0.3, 0.3001, 0.4137):                      # include block-misaligned switch times
        y = render(b, x, SR, [(t_sw, ("order", ["lp", "od"], 20.0))], block=256)
        assert np.abs(np.diff(y)).max() < 1.3 * ref, t_sw
    # the order really changed afterwards
    y = render(b, x, SR, [(0.3, ("order", ["lp", "od"], 20.0))], block=256)
    assert np.allclose(y[:, -4000:], steady_b[:, -4000:], atol=1e-3)
    assert not np.allclose(steady_a[:, -4000:], steady_b[:, -4000:], atol=1e-2)


def test_set_order_validates_and_noop():
    b = Board(chain(), sr=SR, channels=1)
    with pytest.raises(ValueError):
        b.set_order(["gate", "comp"])
    b.set_order(b.names)           # no-op
    assert b._old is None


def test_set_order_crossfade_is_equal_power():
    # two gains: old chain 0 dB, new chain +0 dB identical -> equal-power of identical signals bumps +3 dB at midpoint
    b = Board([Gain(name="a"), Gain(name="b", gain_db=0.0)], sr=SR, max_block=64, channels=1)
    x = np.ones((1, 2000))
    y = render(b, x, SR, [(0.0, ("order", ["b", "a"], 20.0))], block=64)
    mid = y[0, int(0.010 * SR)]
    assert mid == pytest.approx(np.cos(np.pi / 4) + np.sin(np.pi / 4), abs=0.02)
    assert y[0, -1] == pytest.approx(1.0, abs=1e-9)


def test_set_state_applies_order_params_bypass():
    b = Board(chain(), sr=SR, channels=1)
    b.set_state({"order": ["comp", "gate", "od", "eq", "delay", "verb"],
                 "params": {"od": {"drive": 0.1}}, "bypass": {"verb": True}})
    assert b.names[0] == "comp" and b.find("od").get_param("drive") == 0.1 and b.find("verb").bypass


def test_json_preset_round_trip(tmp_path):
    b = Board(chain() + [Parallel([[Chorus(name="ch")], [Gain(name="dry")]], mix=[0.5, 0.5], name="par"),
                         Cab(name="cab", voicing="2x12")], sr=SR, channels=1)
    b.find("od").set_param("drive", 0.33)
    b.find("verb").set_bypass(True)
    d = json.loads(json.dumps(b.to_dict()))
    b2 = Board.from_dict(d, sr=SR, channels=1)
    assert b2.to_dict() == b.to_dict()
    x = guitarish(8000)
    y1 = render(b, x, SR, block=512)
    y2 = render(b2, x, SR, block=512)
    assert np.allclose(y1, y2, atol=1e-9)
    path = tmp_path / "p.json"; b.save(path)
    assert Board.load(path, sr=SR, channels=1).to_dict() == b.to_dict()


def test_duplicate_names_rejected():
    with pytest.raises(ValueError):
        Board([Gain(name="a"), Gain(name="a")])


def test_parallel_blend_and_stereo_matching():
    x = guitarish(6000)[None]
    b = Board([Parallel([[Gain(name="g", gain_db=6.0)], []], mix=[0.5, 0.5], name="par")], sr=SR, channels=1)
    y = render(b, x, SR)
    assert np.allclose(y, 0.5 * x * 10 ** (6 / 20) + 0.5 * x, atol=1e-6)
    b2 = Board([Parallel([[Reverb(name="v", mix=1.0)], [Gain(name="g2")]], mix=[0.5, 0.5], name="par")], sr=SR, channels=1)
    assert render(b2, x, SR).shape[0] == 2                     # mixed mono/stereo branches -> stereo


def test_parallel_block_invariance_and_automation():
    x = guitarish(8000)[None]
    mk = lambda: Board([Parallel([[Overdrive(name="od")], [Gain(name="g")]], mix=[0.7, 0.3], name="par")], sr=SR, channels=1)
    ev = [(0.05, ("param", "par", "mix0", 0.1)), (0.1, ("param", "od", "drive", 0.9))]
    a = render(mk(), x, SR, ev, block=64); b_ = render(mk(), x, SR, ev, block=1000)
    assert np.max(np.abs(a - b_)) < 1e-6


def test_render_events_match_manual_block_processing():
    x = guitarish(30000)[None]
    events = [(0.10, ("param", "od", "drive", 0.95)), (0.15, ("order", ["comp", "gate", "od", "eq", "delay", "verb"])),
              (0.30, ("bypass", "delay", True)), (0.45, ("state", {"params": {"eq": {"b2_gain": -6.0}}})),
              (0.50, ("bypass", "delay", False))]
    y = render(Board(chain(), sr=SR, channels=1), x, SR, events, block=500)
    # manual: same events at exact samples, own block loop (different block size)
    b = Board(chain(), sr=SR, max_block=777, channels=1)
    evs = sorted((int(round(t * SR)), a) for t, a in events)
    cuts = sorted({0, x.shape[1], *[e[0] for e in evs]})
    outs = []
    for s, e in zip(cuts[:-1], cuts[1:]):
        for t0, a in evs:
            if t0 == s:
                b.apply_event(a)
        for k in range(s, e, 777):
            outs.append(np.array(b.process(x[:, k:min(k + 777, e)])))
    man = np.concatenate(outs, axis=1)
    assert np.max(np.abs(y - man)) < 1e-6


def test_render_events_take_effect_on_the_exact_sample():
    x = np.ones((1, 4000))
    b = Board([Gain(name="g", gain_db=0.0)], sr=SR, channels=1)
    b.find("g").params["gain_db"].smoothing_ms = 0.0
    t_ev = 1234 / SR
    y = render(b, x, SR, [(t_ev, ("param", "g", "gain_db", -6.0206))], block=512)
    assert y[0, 1233] == pytest.approx(1.0, abs=1e-6) and y[0, 1234] == pytest.approx(0.5, abs=1e-3)


def test_render_tail_and_float32_output():
    x = np.zeros((1, 1000)); x[0, 0] = 1.0
    y = render(Board([Reverb(name="v", mix=1.0)], sr=SR, channels=1), x, SR, tail_sec=1.0)
    assert y.dtype == np.float32 and y.shape == (2, 1000 + SR) and np.abs(y[:, 1000:]).max() > 0


def test_chain_of_all_tier1_runs_stereo_and_is_finite():
    pedals = [NoiseGate(name="g"), Compressor(name="c"), Wah(name="w"), Overdrive(name="o"), Amp(name="a"),
              Cab(name="cab"), EQ(name="e"), Chorus(name="ch"), Delay(name="d"), Reverb(name="r")]
    y = render(Board(pedals, sr=SR, channels=1), guitarish(20000), SR, block=256)
    assert y.shape[0] == 2 and np.isfinite(y).all()


def test_process_pq_bridge():
    pq = pytest.importorskip("pyquist")
    x = guitarish(5000)
    a = pq.Audio(x.astype(np.float32), SR)                      # (n,1) float32
    b = Board([Gain(name="g", gain_db=6.0)], sr=SR, channels=1)
    out = process_pq(b, a)
    assert isinstance(out, pq.Audio) and out.sample_rate == SR and out.samples.shape == (5000, 1)
    assert out.samples.dtype == np.float32
    assert np.allclose(out.samples[:, 0], x.astype(np.float32) * 10 ** (6 / 20), atol=1e-5)
    st = process_pq(Board([Delay(name="d")], sr=SR, channels=1), a, events=[(0.01, ("param", "d", "mix", 0.9))])
    assert st.samples.shape == (5000, 2)                        # mono in -> stereo out
    stereo_in = pq.Audio(np.stack([x, x], axis=1).astype(np.float32), SR)
    assert process_pq(Board([Gain(name="g")], sr=SR, channels=2), stereo_in).samples.shape == (5000, 2)
