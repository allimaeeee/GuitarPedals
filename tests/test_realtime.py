"""Real-time host logic without audio hardware: call the callback directly."""
import numpy as np
import pytest

from pedalboard import Board, render
from pedalboard.pedals import Amp, DIBox, Delay, Gain, Overdrive, Reverb
from pedalboard.realtime import RealtimeHost, benchmark, list_presets, load_board, warmup

from .conftest import guitarish

SR, B = 48000, 128


def run_host(host, x, in_ch=0, nin=1):
    outs = []
    for s in range(0, len(x) - B + 1, B):
        ind = np.zeros((B, nin), dtype=np.float32); ind[:, in_ch] = x[s:s + B]
        out = np.zeros((B, host.out_channels), dtype=np.float32)
        host.callback(ind, out, B, None, None)
        outs.append(out.copy())
    return np.concatenate(outs)


def test_callback_matches_offline_render():
    x = guitarish(B * 100, sr=SR).astype(np.float32)
    mk = lambda: Board([Overdrive(name="od", drive=0.6), Delay(name="dl", mix=0.2), Reverb(name="rv", mix=0.2)], sr=SR, channels=1, max_block=B)
    host = RealtimeHost(mk(), SR, B)
    got = run_host(host, x)
    want = np.clip(render(mk(), x.astype(np.float64), SR, block=B), -1.0, 1.0)   # host adds a safety clip
    assert got.shape == (len(x) // B * B, 2) and np.max(np.abs(got - want.T[:len(got)])) < 1e-5
    assert host.stats.callbacks == 100 and host.last_error is None


def test_mono_board_goes_to_both_channels_and_channel_select():
    x = guitarish(B * 20, sr=SR).astype(np.float32)
    host = RealtimeHost(Board([Gain(name="g", gain_db=-6.0)], sr=SR, channels=1, max_block=B), SR, B, in_channel=1, in_channels=2)
    y = run_host(host, x, in_ch=1, nin=2)
    assert np.allclose(y[:, 0], y[:, 1]) and np.allclose(y[:, 0], x[:len(y)] * 10 ** (-6 / 20), atol=1e-6)


def test_events_via_queue_apply_param_bypass_order_and_bad_command_is_survived():
    x = np.full(B * 60, 0.1, dtype=np.float32)
    host = RealtimeHost(Board([Gain(name="a", gain_db=0.0), Gain(name="b", gain_db=0.0)], sr=SR, channels=1, max_block=B), SR, B)
    run_host(host, x[:B * 10])
    host.submit(("param", "a", "gain_db", 6.0)); host.submit(("param", "nope", "x", 1))     # second one is invalid
    y = run_host(host, x[:B * 60])
    assert host.stats.errors == 1 and "nope" in host.last_error
    assert y[-1, 0] == pytest.approx(0.1 * 10 ** (6 / 20), rel=1e-3)         # good command still applied
    host.submit(("bypass", "a", True))
    y = run_host(host, x[:B * 60])
    assert y[-1, 0] == pytest.approx(0.1, rel=1e-3)
    host.submit(("order", ["b", "a"]))
    run_host(host, x[:B * 10])
    assert host.board.names == ["b", "a"]


def test_preset_swap_is_click_free_and_changes_sound():
    t = np.arange(SR) / SR
    x = (0.3 * np.sin(2 * np.pi * 220 * t + 1.0)).astype(np.float32)
    host = RealtimeHost(load_board("clean", SR, B), SR, B)
    run_host(host, x[:B * 40])
    ref = np.abs(np.diff(run_host(host, x[:B * 40]), axis=0)).max()
    host.load_preset("crunch")
    y = run_host(host, x)
    assert host.board.names[2] == "od" and host._old is None
    assert np.abs(np.diff(y, axis=0)).max() < 4 * max(ref, 0.05)


def test_master_clip_protects_output_and_di_tap_goes_to_extra_channels():
    x = guitarish(B * 20, sr=SR).astype(np.float32)
    host = RealtimeHost(Board([Gain(name="g", gain_db=36.0)], sr=SR, channels=1, max_block=B), SR, B, master_db=12.0)
    assert np.abs(run_host(host, x)).max() <= 1.0
    b = Board([DIBox(name="di"), Amp(name="amp")], sr=SR, channels=1, max_block=B)
    host = RealtimeHost(b, SR, B, di_out=(2, 3)); host.out_channels = 4
    y = run_host(host, x)
    if host.last_error and "TODO(YOU)" in str(host.last_error):
        pytest.skip("TODO(YOU) pieces are not implemented yet")
    assert np.allclose(y[:, 2], x[:len(y)], atol=1e-6) and np.allclose(y[:, 3], y[:, 2])
    assert not np.allclose(y[:, 0], y[:, 2], atol=1e-2)


def test_benchmark_reports_load_for_all_presets():
    assert set(list_presets()) >= {"clean", "crunch", "funk_wah", "fuzz_lead", "ambient"}
    for name in ("clean", "ambient"):
        r = benchmark(load_board(name, SR, B), SR, B, seconds=1.0)
        assert r["mean_load_pct"] < 100 and r["budget_ms"] == pytest.approx(1e3 * B / SR)
        assert r["blocks"] == SR // B
