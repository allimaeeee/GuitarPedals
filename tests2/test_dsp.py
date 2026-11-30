import numpy as np
import pytest
from scipy.signal import lfilter

from pedalboard2.core import Param
from pedalboard2.dsp import biquad as bq
from pedalboard2.dsp.delayline import modulated_delay_kernel, pow2_at_least, read_hermite
from pedalboard2.dsp.envelope import follower_kernel, ms_to_coef
from pedalboard2.dsp.fft_conv import PartitionedConvolver
from pedalboard2.dsp.ir_synth import cab_ir, reverb_ir
from pedalboard2.dsp.oversample import Oversampler2x
from pedalboard2.dsp.svf import SVF

SR = 44100


# ---- Param ---------------------------------------------------------------
def test_param_one_pole_time_constant():
    p = Param("g", 0.0, min=0, max=1, smoothing_ms=20)
    p.prepare(SR, 4096)
    p.set(1.0)
    y = p.tick(int(0.02 * SR))
    assert y[-1] == pytest.approx(1 - np.exp(-1), abs=2e-3)  # 63% after one time constant


def test_param_block_split_equals_whole():
    a = Param("g", 0.0, smoothing_ms=30); b = Param("g", 0.0, smoothing_ms=30)
    a.prepare(SR, 4096); b.prepare(SR, 4096)
    a.set(0.8); b.set(0.8)
    whole = a.tick(3000).copy()
    parts = np.concatenate([b.tick(1000).copy(), b.tick(7).copy(), b.tick(1993).copy()])
    assert np.allclose(whole, parts, atol=1e-12)


def test_param_clamps_and_log():
    p = Param("f", 1000.0, min=20, max=20000, log=True)
    p.prepare(SR, 64)
    p.set(1e9)
    assert p.value == 20000
    p.set(20)
    y = p.tick(64)
    assert np.all(np.diff(y) <= 0) and y[0] < 1000  # log-domain smoothing is monotone


# ---- biquad --------------------------------------------------------------
@pytest.mark.parametrize("kind,gain", [("peaking", 6.0), ("peaking", -9.0), ("lowshelf", 6.0), ("highshelf", -6.0)])
def test_rbj_gain_at_center(kind, gain):
    co = bq.rbj(kind, 1000.0, SR, 1.0, gain)
    h = bq.section_response(co, [1000.0], SR)
    if kind == "peaking":
        assert 20 * np.log10(abs(h[0])) == pytest.approx(gain, abs=1e-6)
    else:  # shelf: gain/2 at the corner (A^2 relation), full gain far away
        assert 20 * np.log10(abs(h[0])) == pytest.approx(gain / 2, abs=0.1)
        far = bq.section_response(co, [30.0 if kind == "lowshelf" else 18000.0], SR)
        assert 20 * np.log10(abs(far[0])) == pytest.approx(gain, abs=0.3)


def test_biquad_matches_scipy_and_state_carries():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((2, 5000))
    co = bq.rbj("lowpass", 2000.0, SR, 1.5)
    ref = np.stack([lfilter(co[:3, 0], [1, co[3, 0], co[4, 0]], x[c]) for c in range(2)])
    z = np.zeros((2, 2)); y = np.empty_like(x)
    for s in range(0, 5000, 333):
        bq.biquad_run(x[:, s:s + 333], co, z, y[:, s:s + 333])
    assert np.allclose(y, ref, atol=1e-10)


def test_biquad_time_varying_continuity():
    n = 4000
    x = np.sin(2 * np.pi * 300 * np.arange(n) / SR)[None]
    f0 = np.geomspace(200, 8000, n)
    co = bq.rbj("lowpass", f0, SR, 2.0)
    y = np.empty_like(x); bq.biquad_run(x, co, np.zeros((1, 2)), y)
    assert np.max(np.abs(np.diff(y))) < 0.1 and np.isfinite(y).all()


# ---- svf -----------------------------------------------------------------
def test_svf_lowpass_corner_and_bandpass_peak():
    def gain(mode, f, fc=1000.0, q=0.7071):
        s = SVF(SR, 1); n = 20000
        x = np.sin(2 * np.pi * f * np.arange(n) / SR)[None]; y = np.empty_like(x)
        s.run(x, y, fc, q, mode)
        return 20 * np.log10(np.sqrt(np.mean(y[0, n // 2:] ** 2)) / np.sqrt(np.mean(x[0, n // 2:] ** 2)))
    assert gain("lowpass", 1000.0) == pytest.approx(-3.01, abs=0.15)
    assert gain("lowpass", 100.0) == pytest.approx(0.0, abs=0.1)
    assert gain("bandpass", 1000.0, q=8.0) == pytest.approx(0.0, abs=0.1)
    assert gain("bandpass", 2000.0, q=8.0) < -10


# ---- delay line ----------------------------------------------------------
def test_hermite_integer_delay_exact_and_fractional_accurate():
    L = 1024; row = np.zeros(L); x = np.sin(2 * np.pi * 0.01 * np.arange(300))
    row[:300] = x
    assert read_hermite(row, 300, 17.0, L - 1) == x[300 - 17]
    v = read_hermite(row, 300, 17.37, L - 1)
    assert v == pytest.approx(np.sin(2 * np.pi * 0.01 * (300 - 17.37)), abs=1e-4)


def test_modulated_delay_impulse_position():
    n = 800; x = np.zeros((1, n)); x[0, 10] = 1.0
    buf = np.zeros((1, pow2_at_least(2000))); y = np.empty_like(x)
    modulated_delay_kernel(x, buf, 0, np.full((1, n), 100.0), y)
    assert np.argmax(y[0]) == 110 and y[0, 110] == 1.0


# ---- envelope follower ---------------------------------------------------
def test_follower_attack_release():
    n = 20000; x = np.zeros((1, n)); x[0, 1000:10000] = 1.0
    out = np.empty(n); st = np.zeros(1)
    follower_kernel(x, ms_to_coef(1.0, SR)[None], ms_to_coef(50.0, SR)[None], st, out)
    assert out[1000 + 200] > 0.95 and out[9999] > 0.99 and out[-1] < 0.05


# ---- partitioned convolution --------------------------------------------
@pytest.mark.parametrize("L,P", [(100, 128), (128, 128), (1000, 128), (20000, 256), (5000, 64)])
@pytest.mark.parametrize("block", [1, 37, 128, 1000])
def test_partitioned_conv_matches_numpy(L, P, block):
    rng = np.random.default_rng(L + block)
    x = rng.standard_normal((2, 3000)); h = rng.standard_normal((2, L)) * np.exp(-np.arange(L) / (L / 4))
    conv = PartitionedConvolver(h, 2, P=P)
    y = np.concatenate([conv.process(x[:, s:s + block]) for s in range(0, 3000, block)], axis=1)
    ref = np.stack([np.convolve(x[c], h[c])[:3000] for c in range(2)])
    assert np.max(np.abs(y - ref)) < 1e-9 * max(1, np.abs(ref).max())


def test_partitioned_conv_zero_latency():
    h = np.zeros((1, 5000)); h[0, 0] = 1.0; h[0, 4000] = 0.5
    conv = PartitionedConvolver(h, 1, P=128)
    x = np.zeros((1, 6000)); x[0, 7] = 1.0
    y = conv.process(x)
    assert y[0, 7] == pytest.approx(1.0) and y[0, 4007] == pytest.approx(0.5)


# ---- oversampler ---------------------------------------------------------
def test_oversampler_passband_and_latency():
    os = Oversampler2x(1); n = 4096
    x = np.sin(2 * np.pi * 1000 * np.arange(n) / SR)[None]
    y = os.down(os.up(x))
    d = int(Oversampler2x.latency)
    assert np.allclose(y[0, 200 + d:], x[0, 200:n - d], atol=2e-3)  # unity gain, delayed by `latency`
    os.reset(); imp = np.zeros((1, 256)); imp[0, 0] = 1
    r = os.down(os.up(imp))
    assert np.argmax(np.abs(r[0])) == d


def test_oversampler_block_invariance():
    rng = np.random.default_rng(0); x = rng.standard_normal((1, 3000))
    a = Oversampler2x(1); whole = a.down(np.tanh(3 * a.up(x)))
    b = Oversampler2x(1)
    parts = np.concatenate([b.down(np.tanh(3 * b.up(x[:, s:s + 101]))) for s in range(0, 3000, 101)], axis=1)
    assert np.allclose(whole, parts, atol=1e-12)


def test_oversampling_reduces_aliasing():
    n = SR; f = 9000.0
    x = (np.sin(2 * np.pi * f * np.arange(n) / SR) * 4)[None]
    plain = np.tanh(x)
    os = Oversampler2x(1); ov = os.down(np.tanh(os.up(x)))

    def alias_energy(y):
        S = np.abs(np.fft.rfft(y[0, 4000:4000 + 32768] * np.hanning(32768)))
        freqs = np.fft.rfftfreq(32768, 1 / SR)
        harm = np.zeros_like(S, dtype=bool)
        for k in range(1, 3):
            harm |= np.abs(freqs - k * 3 * f) < 40  # 27k folds to 17.1k: legit odd harmonics: f, 3f
        harm |= np.abs(freqs - f) < 40
        return np.sum(S[~harm & (freqs > 100)] ** 2)
    assert alias_energy(ov) < 0.2 * alias_energy(plain)


# ---- IR synthesis --------------------------------------------------------
def test_reverb_ir_properties():
    ir = reverb_ir(SR, decay=1.5, damping=0.5, predelay_ms=10)
    assert ir.shape[0] == 2 and np.allclose(np.sum(ir ** 2, axis=1), 1.0)
    assert np.all(ir[:, :int(0.009 * SR)] == 0)                      # pre-delay
    assert abs(np.corrcoef(ir[0], ir[1])[0, 1]) < 0.1                 # decorrelated channels
    e = np.cumsum(ir[0][::-1] ** 2)[::-1]
    edc = 10 * np.log10(e / e[0] + 1e-30)
    t30 = np.argmax(edc < -30) / SR                                  # Schroeder decay curve
    assert 0.25 * 1.5 < t30 < 1.0 * 1.5                               # -30 dB at ~ RT60/2 (damped highs shorten it)


def test_cab_ir_voicings():
    f = np.fft.rfftfreq(8192, 1 / SR)
    for v in ("4x12", "2x12", "1x12"):
        H = np.abs(np.fft.rfft(cab_ir(SR, v), 8192))
        db = 20 * np.log10(H + 1e-12)
        assert db[np.argmin(abs(f - 2800))] > db[np.argmin(abs(f - 100))] - 3 or v != "4x12"
        assert db[np.argmin(abs(f - 10000))] < db[np.argmin(abs(f - 2000))] - 15   # steep top roll-off
        assert db[np.argmin(abs(f - 30))] < db[np.argmin(abs(f - 400))] - 10       # low cut
    flat = 20 * np.log10(np.abs(np.fft.rfft(cab_ir(SR, "direct"), 8192))[(f > 100) & (f < 10000)])
    assert np.ptp(flat) < 1.5
