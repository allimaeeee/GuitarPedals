"""Spectrogram helpers (tests skip until the TODO(YOU) pieces in pedalboard/spectro.py are written)."""
import numpy as np
import pytest

from pedalboard.spectro import Spectrogram, Tap, freq_label, offline_spectrogram, ramp_text

SR = 48000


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


def test_offline_spectrogram_shape_scale_and_frequency():
    d = offline_spectrogram(sine(1000.0, SR, 0.3), SR, hop_s=0.1)
    f, db = np.array(d["freqs_hz"]), np.array(d["db"])
    assert db.shape == (64, len(d["times"])) and (np.diff(f) > 0).all() and 9 <= len(d["times"]) <= 12
    mid = db.shape[1] // 2
    assert abs(f[np.argmax(db[:, mid])] - 1000.0) < 100.0
    assert db[:, mid].max() == pytest.approx(20 * np.log10(0.3), abs=2.5)
    stereo = offline_spectrogram(np.stack([sine(1000.0, SR, 0.3)] * 2), SR)
    assert stereo["db"] == d["db"]
