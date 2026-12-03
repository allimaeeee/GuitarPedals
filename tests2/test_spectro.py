"""Spectrogram helpers, the realtime taps, and the terminal spectrogram view."""
import numpy as np
import pytest

from pedalboard2 import Board
from pedalboard2.pedals import Gain, Overdrive
from pedalboard2.realtime import RealtimeHost
from pedalboard2.spectro import Spectrogram, Tap, freq_label, ramp_text
from pedalboard2.tui import Browser

SR, B = 48000, 128


def sine(f, n, amp=0.5, sr=SR):
    return amp * np.sin(2 * np.pi * f * np.arange(n) / sr)


def test_tap_ring_buffer_wraps_and_pads():
    t = Tap(n=10)
    assert np.array_equal(t.latest(4), np.zeros(4))
    t.write(np.arange(1, 8, dtype=np.float32))
    t.write(np.arange(8, 15, dtype=np.float32))           # wraps around the end
    assert np.array_equal(t.latest(5), np.arange(10, 15))
    assert np.array_equal(t.latest(10), np.arange(5, 15))
    t2 = Tap(n=10); t2.write(np.array([1.0, 2.0], dtype=np.float32))
    assert np.array_equal(t2.latest(4), [0, 0, 1, 2])


def test_a_sine_lights_the_right_band_at_the_right_level():
    sp = Spectrogram(SR)
    col = sp.column(sine(1000.0, 4096, 0.5))
    peak = np.argmax(col)
    assert abs(sp.centers[peak] - 1000.0) / 1000.0 < 0.1
    assert col[peak] == pytest.approx(20 * np.log10(0.5), abs=2.0)          # about -6 dBFS
    assert col[peak] > col[np.argmin(abs(sp.centers - 100.0))] + 40         # far from the sine: quiet


def test_grid_orientation_scale_and_scrolling():
    sp = Spectrogram(SR)
    for _ in range(10):
        sp.push(sine(3000.0, 4096))
    g = sp.grid(12, 8)
    assert g.shape == (12, 8) and g.min() >= 0 and g.max() <= 15
    top = sp.row_freqs(12)
    assert top[0] > top[-1]                                                  # row 0 = highest frequency
    assert abs(np.log(top[np.argmax(g[:, -1])] / 3000.0)) < 0.5              # brightest row is near 3 kHz
    before = g.copy()
    for _ in range(3):
        sp.push(np.zeros(4096))
    assert (sp.grid(12, 8)[:, -1] == 0).all() and not np.array_equal(sp.grid(12, 8), before)


def test_same_scale_for_both_panels_and_ramp_text():
    quiet, loud = Spectrogram(SR), Spectrogram(SR)
    quiet.push(sine(500.0, 4096, 0.01)); loud.push(sine(500.0, 4096, 0.5))
    assert loud.grid(16, 1).max() > quiet.grid(16, 1).max()
    assert ramp_text(np.array([0, 15])) == " @" and freq_label(1000) == "1k" and freq_label(300) == "300"


def run_host(host, x):
    for s in range(0, len(x) - B + 1, B):
        out = np.zeros((B, 2), dtype=np.float32)
        host.callback(x[s:s + B, None].astype(np.float32), out, B, None, None)
    return out


def test_realtime_host_feeds_the_taps():
    host = RealtimeHost(Board([Gain(name="g", gain_db=-6.0206)], sr=SR, channels=1, max_block=B), SR, B)
    x = sine(440.0, B * 80, 0.4)
    run_host(host, x)
    assert np.allclose(host.tap_in.latest(B * 10), x[-B * 10:], atol=1e-6)
    assert np.allclose(host.tap_out.latest(B * 10), 0.5 * x[-B * 10:], atol=1e-3)     # after the board, at half level


def test_terminal_spectrogram_view_fits_and_shows_both_panels():
    b = Browser(sr=SR, block=B, start_effect="Overdrive")
    b.host = RealtimeHost(b.board, SR, B)                    # not started: we drive the callback and the clock
    x = sine(220.0, B * 400, 0.3)
    t = 100.0
    b.tick(t)
    for k in range(0, 400, 20):
        run_host(b.host, x[k * B:(k + 20) * B])
        t += 0.06
        b.tick(t)
    b.toggle_view()
    for w, h in [(100, 40), (80, 24), (60, 16), (40, 8)]:
        lines = b.main_lines(w, h)
        text = "\n".join(t_ for _, t_ in lines)
        assert len(lines) == h and all(len(t_) <= w for _, t_ in lines), (w, h)
    lines = b.main_lines(100, 40)
    text = "\n".join(t_ for _, t_ in lines)
    assert "INPUT" in text and "OUTPUT" in text and "OVERDRIVE" in text.upper() and "v: controls" in text
    assert len(b.cell_rows) >= 12 and all(x0 == 6 for x0, _ in b.cell_rows.values())
    out_rows = [lv for y, (x0, lv) in b.cell_rows.items() if y > 20]
    in_rows = [lv for y, (x0, lv) in b.cell_rows.items() if y <= 20]
    assert max(r.max() for r in in_rows) > 6                  # the 220 Hz sine is visible at the input
    assert sum(int(r.sum()) for r in out_rows) > sum(int(r.sum()) for r in in_rows)   # overdrive adds harmonics
    assert any(ch in text for ch in "@%#*")                   # the plain-text ramp is drawn too
    b.toggle_view()
    assert b.cell_rows == {} or b.main_lines(100, 40) and b.cell_rows == {}


def test_tick_only_runs_with_live_audio():
    b = Browser(sr=SR, block=B, start_effect="Gain")
    assert b.tick(1.0) == 0 and b.tick(5.0) == 0
