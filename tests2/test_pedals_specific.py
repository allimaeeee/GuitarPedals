import numpy as np
import pytest

from pedalboard2.dsp.ir_synth import cab_ir, reverb_ir
from pedalboard2.pedals import (Amp, Cab, Chorus, Compressor, Delay, Distortion, EQ, Filter, Fuzz,
                                Gain, NoiseGate, Overdrive, Reverb, Wah)

from .conftest import SR, run_blocks, tone_gain_db


def sine(f, secs, amp=0.1):
    return amp * np.sin(2 * np.pi * f * np.arange(int(secs * SR)) / SR)[None]


# ---- Gain ----------------------------------------------------------------
def test_gain_db():
    assert tone_gain_db(lambda: Gain(name="p"), 440, gain_db=6.0) == pytest.approx(6.0, abs=0.01)
    assert tone_gain_db(lambda: Gain(name="p"), 440, gain_db=-20.0) == pytest.approx(-20.0, abs=0.01)


# ---- EQ ------------------------------------------------------------------
@pytest.mark.parametrize("band,f,gain", [("b1", 300, 9.0), ("b2", 1000, 6.0), ("b3", 3500, -8.0),
                                         ("ls", 100, 6.0), ("hs", 8000, -6.0)])
def test_eq_response_at_target_frequency(band, f, gain):
    mk = lambda: EQ(name="p", **{f"{band}_freq": float(f), f"{band}_gain": gain})
    p = mk(); p.prepare(SR, 512, 1)
    resp = p.response([f])[0]
    expected = gain / 2 if band in ("ls", "hs") else gain   # shelf corner is at half the shelf gain
    assert resp == pytest.approx(expected, abs=0.5)
    # and measured through process() with a sine
    meas = tone_gain_db(mk, f)
    assert meas == pytest.approx(expected, abs=0.5)


def test_eq_flat_by_default_and_shelf_extremes():
    assert tone_gain_db(lambda: EQ(name="p"), 1000) == pytest.approx(0.0, abs=0.01)
    assert tone_gain_db(lambda: EQ(name="p", ls_gain=6.0), 30) == pytest.approx(6.0, abs=0.5)
    assert tone_gain_db(lambda: EQ(name="p", hs_gain=-6.0), 18000) == pytest.approx(-6.0, abs=0.7)


# ---- Filter --------------------------------------------------------------
def test_filter_lowpass_and_highpass():
    lp = lambda: Filter(name="p", mode="lowpass", cutoff=1000.0, resonance=0.7071)
    assert tone_gain_db(lp, 1000) == pytest.approx(-3.0, abs=0.5)
    assert tone_gain_db(lp, 100) == pytest.approx(0.0, abs=0.3)
    assert tone_gain_db(lp, 8000) < -30
    hp = lambda: Filter(name="p", mode="highpass", cutoff=1000.0, resonance=0.7071)
    assert tone_gain_db(hp, 1000) == pytest.approx(-3.0, abs=0.5)
    assert tone_gain_db(hp, 8000) == pytest.approx(0.0, abs=0.3)
    assert tone_gain_db(hp, 100) < -30


def test_filter_resonance_peaks():
    mk = lambda q: (lambda: Filter(name="p", mode="lowpass", cutoff=1000.0, resonance=q))
    assert tone_gain_db(mk(10.0), 1000) == pytest.approx(20.0, abs=1.0)   # +20 dB at Q=10


# ---- Wah -----------------------------------------------------------------
def test_wah_manual_center_follows_pedal():
    mk = lambda pos: (lambda: Wah(name="p", pedal=pos, freq_min=400.0, freq_max=2000.0, q=6.0))
    assert tone_gain_db(mk(0.0), 400) == pytest.approx(0.0, abs=0.5)
    assert tone_gain_db(mk(1.0), 2000) == pytest.approx(0.0, abs=0.5)
    assert tone_gain_db(mk(0.0), 2000) < -15
    assert tone_gain_db(mk(1.0), 400) < -15


def test_wah_envelope_opens_with_level():
    from .conftest import run_blocks
    quiet, loud = 0.01, 0.4
    def rms_out(a):
        p = Wah(name="p", mode="envelope", freq_min=300.0, freq_max=3000.0, q=6.0, sens=8.0)
        y = run_blocks(p, sine(2000, 0.6, a), 512)
        return np.sqrt(np.mean(y[0, -8000:] ** 2)) / a
    assert rms_out(loud) > 3 * rms_out(quiet)   # loud pick opens filter toward 3 kHz, quiet stays low


def test_wah_lfo_tempo_sync_rate():
    p = Wah(name="p", mode="lfo", sync="on", bpm=120.0, division="1/4", freq_min=300.0, freq_max=3000.0, q=8.0, depth=1.0)
    x = sine(3000, 4.0, 0.3)   # = freq_max: the sweep reaches it once per LFO cycle
    y = run_blocks(p, x, 512)
    env = np.abs(y[0])
    k = int(0.002 * SR); sm = np.convolve(env, np.ones(k) / k, "same")
    spec = np.abs(np.fft.rfft(sm - sm.mean())); f = np.fft.rfftfreq(len(sm), 1 / SR)
    assert f[np.argmax(spec[1:]) + 1] == pytest.approx(2.0, abs=0.1)   # 1/4 note @120 bpm = 2 Hz


# ---- Gate ----------------------------------------------------------------
def test_gate_attenuates_below_threshold_and_passes_above():
    rng = np.random.default_rng(0)
    noise = 0.002 * rng.standard_normal(SR)                 # about -54 dBFS rms
    mk = lambda: NoiseGate(name="p", threshold_db=-40.0, range_db=-60.0, release_ms=20.0)
    y = run_blocks(mk(), noise[None], 512)
    assert np.sqrt(np.mean(y[0, 8000:] ** 2)) < 0.05 * np.sqrt(np.mean(noise ** 2))
    loud = sine(220, 0.5, 0.3)
    y = run_blocks(mk(), loud, 512)
    assert np.allclose(y[0, 4000:], loud[0, 4000:], atol=1e-3)


def test_gate_hysteresis_and_hold():
    # a decaying tone passes through the hysteresis band without chatter; gate closes after hold
    n = SR; t = np.arange(n) / SR
    env = np.exp(-t * 6.0)
    x = (0.5 * env * np.sin(2 * np.pi * 440 * t))[None]
    p = NoiseGate(name="p", threshold_db=-30.0, hysteresis_db=6.0, hold_ms=100.0, release_ms=30.0, range_db=-80.0)
    y = run_blocks(p, x, 256)
    gain = np.abs(y[0]) / (np.abs(x[0]) + 1e-12)
    g = gain[np.abs(x[0]) > 1e-3]
    # opens once, closes once: count transitions of the smoothed gain across 0.5
    open_ = np.convolve(np.abs(y[0]), np.ones(200) / 200, "same") > 0.5 * np.convolve(np.abs(x[0]), np.ones(200) / 200, "same")
    trans = np.count_nonzero(np.diff(open_[2000:].astype(int)))
    assert trans <= 2
    lvl_close = 20 * np.log10(0.5 * np.exp(-6 * (np.argmax(np.convolve(np.abs(y[0]), np.ones(441)/441, "same")[2000:] < 1e-3) + 2000) / SR) + 1e-12)
    assert lvl_close < -30 - 6 + 3   # closed only after falling below threshold - hysteresis (+hold)


# ---- Compressor ----------------------------------------------------------
@pytest.mark.parametrize("ratio,level_db", [(4.0, -10.0), (10.0, -12.0), (2.0, -6.0)])
def test_compressor_gain_reduction_matches_ratio(ratio, level_db):
    thr = -30.0
    A = np.sqrt(2) * 10 ** (level_db / 20)                  # sine whose RMS is level_db
    mk = lambda: Compressor(name="p", threshold_db=thr, ratio=ratio, knee_db=0.0, attack_ms=1.0,
                            release_ms=50.0, makeup_db=0.0, detector="rms")
    got = tone_gain_db(mk, 1000.0, amp=A, secs=1.0)
    expected = -(level_db - thr) * (1 - 1 / ratio)
    assert got == pytest.approx(expected, abs=0.3)


def test_compressor_below_threshold_unity_and_makeup():
    mk = lambda **kw: (lambda: Compressor(name="p", threshold_db=-10.0, ratio=8.0, knee_db=0.0, **kw))
    assert tone_gain_db(mk(), 1000.0, amp=0.05) == pytest.approx(0.0, abs=0.05)
    assert tone_gain_db(mk(makeup_db=6.0), 1000.0, amp=0.05) == pytest.approx(6.0, abs=0.05)


def test_compressor_soft_knee_is_between_hard_curves():
    lvl = -30.0; A = np.sqrt(2) * 10 ** (lvl / 20)             # exactly at threshold
    hard = tone_gain_db(lambda: Compressor(name="p", threshold_db=lvl, ratio=4.0, knee_db=0.0), 1000, amp=A, secs=1.0)
    soft = tone_gain_db(lambda: Compressor(name="p", threshold_db=lvl, ratio=4.0, knee_db=12.0), 1000, amp=A, secs=1.0)
    assert hard == pytest.approx(0.0, abs=0.1)
    # at the threshold the soft knee already removes (1/R - 1)*(W/2)^2/(2W) dB = -1.125 dB
    assert soft == pytest.approx(-1.125, abs=0.2)


def test_compressor_attack_time():
    # step from silence to loud tone: gain reduction should take ~attack_ms to develop
    p = Compressor(name="p", threshold_db=-30.0, ratio=20.0, knee_db=0.0, attack_ms=50.0, release_ms=200.0)
    x = sine(1000, 0.5, 0.5)
    y = run_blocks(p, x, 256)
    early = np.abs(y[0, 400:900]).max() / 0.5
    late = np.abs(y[0, -2000:]).max() / 0.5
    assert early > 3 * late


# ---- Overdrive / Fuzz / Distortion / Amp --------------------------------
def _harmonic_db(y, f, k, secs_skip=0.1):
    seg = y[0, int(secs_skip * SR):]
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg))))
    fr = np.fft.rfftfreq(len(seg), 1 / SR)
    pick = lambda ff: S[np.argmin(abs(fr - ff))]
    return 20 * np.log10(pick(k * f) / pick(f) + 1e-12)


def test_overdrive_adds_even_harmonics_and_more_drive_more_distortion():
    f = 220.0
    lo = run_blocks(Overdrive(name="p", drive=0.2), sine(f, 0.5, 0.2), 512)
    hi = run_blocks(Overdrive(name="p", drive=0.9), sine(f, 0.5, 0.2), 512)
    assert _harmonic_db(hi, f, 3) > _harmonic_db(lo, f, 3) + 6
    assert _harmonic_db(hi, f, 2) > -40                       # asymmetric: even harmonic present
    sym = run_blocks(Overdrive(name="p", drive=0.9, asymmetry=0.0), sine(f, 0.5, 0.2), 512)
    assert _harmonic_db(sym, f, 2) < _harmonic_db(hi, f, 2) - 6   # symmetric curve: 2nd harmonic much weaker


def test_overdrive_output_bounded_and_dc_free():
    y = run_blocks(Overdrive(name="p", drive=1.0), sine(220, 1.0, 0.5), 512)
    assert np.abs(y).max() < 2.0 and abs(np.mean(y[0, 10000:])) < 0.02


def test_fuzz_clips_hard_and_gate_squashes_quiet_notes():
    loud = run_blocks(Fuzz(name="p", fuzz=1.0, gate=0.0), sine(220, 0.5, 0.3), 512)
    assert np.abs(loud).max() < 1.5
    quiet_open = run_blocks(Fuzz(name="p", fuzz=0.3, gate=0.0), sine(220, 0.5, 0.01), 512)
    quiet_gated = run_blocks(Fuzz(name="p", fuzz=0.3, gate=1.0), sine(220, 0.5, 0.01), 512)
    assert np.abs(quiet_gated).max() < 0.5 * np.abs(quiet_open).max()


def test_distortion_modes_differ_and_modern_is_tighter():
    f = 110.0
    v = run_blocks(Distortion(name="p", mode="vintage", gain=0.8), sine(f, 0.5, 0.3), 512)
    m = run_blocks(Distortion(name="p", mode="modern", gain=0.8), sine(f, 0.5, 0.3), 512)
    assert not np.allclose(v, m, atol=1e-3)
    assert np.isfinite(v).all() and np.isfinite(m).all()
    # modern has a tight low end: a 55 Hz tone is attenuated more than in vintage
    lo_v = run_blocks(Distortion(name="p", mode="vintage", gain=0.2), sine(55, 0.5, 0.05), 512)
    lo_m = run_blocks(Distortion(name="p", mode="modern", gain=0.2), sine(55, 0.5, 0.05), 512)
    assert np.sqrt(np.mean(lo_m[0, -8000:] ** 2)) < np.sqrt(np.mean(lo_v[0, -8000:] ** 2))


def test_distortion_oversampling_reduces_aliasing_audibly():
    # 5 kHz tone through high gain: aliased products land between harmonics.
    y = run_blocks(Distortion(name="p", mode="modern", gain=1.0), sine(5000, 1.0, 0.3), 512)
    seg = y[0, 8000:8000 + 32768]; S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)))); fr = np.fft.rfftfreq(len(seg), 1 / SR)
    harmonics = np.zeros_like(S, bool)
    for k in range(1, 5):
        folded = (k * 5000.0) % SR
        folded = SR - folded if folded > SR / 2 else folded
        harmonics |= np.abs(fr - folded) < 60
    # non-harmonic energy small relative to total (alias products suppressed by the filters)
    assert np.sum(S[~harmonics] ** 2) < 0.02 * np.sum(S ** 2)


def test_amp_clean_to_lead_and_tone_stack():
    f = 220.0
    clean = run_blocks(Amp(name="p", gain=0.05), sine(f, 0.6, 0.05), 512)
    lead = run_blocks(Amp(name="p", gain=1.0), sine(f, 0.6, 0.3), 512)
    assert _harmonic_db(lead, f, 3) > _harmonic_db(clean, f, 3) + 10
    bass_up = lambda b: (lambda: Amp(name="p", gain=0.05, bass=b))
    assert tone_gain_db(bass_up(1.0), 80, amp=0.02) > tone_gain_db(bass_up(0.0), 80, amp=0.02) + 15
    tre = lambda t: (lambda: Amp(name="p", gain=0.05, treble=t))
    assert tone_gain_db(tre(1.0), 6000, amp=0.02) > tone_gain_db(tre(0.0), 6000, amp=0.02) + 15


def test_amp_sag_reduces_gain_on_loud_input():
    def tail_gain(sag):
        p = Amp(name="p", gain=0.3, sag=sag)
        y = run_blocks(p, sine(220, 1.0, 0.5), 512)
        return np.sqrt(np.mean(y[0, -4000:] ** 2))
    assert tail_gain(1.0) < tail_gain(0.0)


# ---- Delay ---------------------------------------------------------------
def test_delay_time_correct_to_the_sample():
    for ms, expect in ((10.0, 441), (100.0, 4410), (20.0, 882)):   # whole numbers of samples at 44.1 kHz
        p = Delay(name="p", stereo=False, time_ms=ms, feedback=0.0, mix=1.0)
        x = np.zeros((1, 20000)); x[0, 100] = 1.0
        # settle smoothing: params are snapped at prepare, no ramp
        y = run_blocks(p, x, 512)
        idx = np.nonzero(np.abs(y[0]) > 1e-9)[0]
        assert list(idx) == [100, 100 + expect]
        assert y[0, 100 + expect] == pytest.approx(1.0, abs=1e-12)


def test_delay_feedback_repeats_decay_geometrically():
    p = Delay(name="p", stereo=False, time_ms=100.0, feedback=0.5, mix=1.0, lp_hz=18000.0)
    x = np.zeros((1, 30000)); x[0, 0] = 1.0
    y = run_blocks(p, x, 512)
    d = 4410
    peaks = [np.abs(y[0, k * d - 3:k * d + 3]).max() for k in (1, 2, 3)]
    assert peaks[1] == pytest.approx(0.5 * peaks[0], rel=0.15) and peaks[2] < peaks[1]


def test_delay_lowpass_darkens_repeats():
    def hf(lp):
        p = Delay(name="p", stereo=False, time_ms=50.0, feedback=0.9, mix=1.0, lp_hz=lp)
        rng = np.random.default_rng(0); x = np.zeros((1, 20000)); x[0, :200] = rng.standard_normal(200)
        y = run_blocks(p, x, 512)[0, 2205 * 4: 2205 * 5]
        S = np.abs(np.fft.rfft(y)); f = np.fft.rfftfreq(len(y), 1 / SR)
        return S[f > 8000].sum() / S.sum()
    assert hf(1500.0) < 0.5 * hf(16000.0)


def test_delay_tempo_sync():
    p = Delay(name="p", stereo=False, sync="on", bpm=120.0, division="1/4", feedback=0.0, mix=1.0)
    x = np.zeros((1, 40000)); x[0, 0] = 1.0
    y = run_blocks(p, x, 512)
    assert np.argmax(np.abs(y[0, 1:])) + 1 == 22050            # 500 ms at 120 bpm


def test_delay_pingpong_alternates_channels():
    p = Delay(name="p", pingpong="on", time_ms=100.0, feedback=0.7, mix=1.0, lp_hz=18000.0)
    x = np.zeros((1, 30000)); x[0, 0] = 1.0
    y = run_blocks(p, x, 512)
    d = 4410
    amp = lambda c, k: np.abs(y[c, k * d - 3:k * d + 3]).max()
    assert amp(0, 1) > 0.9 and amp(1, 1) < 1e-6                 # echo 1: left only
    assert amp(1, 2) > 0.3 and amp(0, 2) < 1e-6                 # echo 2: right only
    assert amp(0, 3) > 0.1 and amp(1, 3) < 1e-6                 # echo 3: left again


def test_delay_self_oscillation_stays_bounded():
    p = Delay(name="p", stereo=False, time_ms=20.0, feedback=1.05, mix=1.0, lp_hz=18000.0)
    rng = np.random.default_rng(1)
    y = run_blocks(p, rng.uniform(-1, 1, (1, 3 * SR)), 512)
    assert np.isfinite(y).all() and np.abs(y).max() < 10


# ---- Chorus --------------------------------------------------------------
def test_chorus_is_stereo_decorrelated_and_modulates_pitch():
    p = Chorus(name="p", rate=1.0, depth_ms=4.0, mix=1.0, spread=1.0)
    y = run_blocks(p, sine(440, 2.0, 0.3), 512)
    assert y.shape[0] == 2
    assert not np.allclose(y[0], y[1], atol=1e-3)
    # modulated delay -> frequency modulation: spectrum has sidebands around 440 Hz
    S = np.abs(np.fft.rfft(y[0, SR // 2:SR // 2 + 32768] * np.hanning(32768))); f = np.fft.rfftfreq(32768, 1 / SR)
    side = S[(abs(f - 440) > 3) & (abs(f - 440) < 40)].sum()
    assert side > 0.05 * S[np.argmin(abs(f - 440))]
    # mix=0 passes the dry signal on both channels
    d = run_blocks(Chorus(name="p", mix=0.0), sine(440, 0.3, 0.3), 512)
    assert np.allclose(d[0], d[1]) and np.allclose(d[0], sine(440, 0.3, 0.3)[0], atol=1e-12)


# ---- Reverb / Cab --------------------------------------------------------
def test_reverb_impulse_response_equals_synthesized_ir():
    p = Reverb(name="p", mix=1.0, decay_s=1.0, damping=0.4, predelay_ms=8.0)
    ir = reverb_ir(SR, 1.0, 0.4, 8.0, channels=2)
    x = np.zeros((1, ir.shape[1] + 1000)); x[0, 0] = 1.0
    y = run_blocks(p, x, 333)
    assert np.max(np.abs(y[:, :ir.shape[1]] - ir)) < 1e-9


def test_reverb_tail_and_mix_zero_is_dry():
    p = Reverb(name="p", mix=0.5, decay_s=2.0)
    x = np.zeros((1, 3 * SR)); x[0, :400] = 0.5
    y = run_blocks(p, x, 512)
    assert np.sqrt(np.mean(y[:, SR:SR + 4000] ** 2)) > 1e-4      # tail present 1 s later
    d = run_blocks(Reverb(name="p", mix=0.0), sine(300, 0.2), 512)
    assert np.allclose(d[0], sine(300, 0.2)[0]) and np.allclose(d[1], d[0])


def test_reverb_parameter_switch_rebuilds_ir_without_click():
    p = Reverb(name="p", mix=1.0, decay_s=1.0)
    p.prepare(SR, 256, 1)
    x = sine(300, 1.0, 0.3)
    ys = []
    for s in range(0, SR, 256):
        if s == 256 * 40:
            p.set_param("decay_s", 4.0)
        ys.append(np.array(p.process(x[:, s:s + 256])))
    y = np.concatenate(ys, axis=1)
    assert np.abs(np.diff(y, axis=1)).max() < 0.2
    assert p.get_param("decay_s") == 4.0


def test_cab_voicings_response():
    f = lambda v, hz: tone_gain_db(lambda: Cab(name="p", voicing=v), hz)
    for v in ("4x12", "2x12", "1x12"):
        assert f(v, 3000) > f(v, 8000) + 10                   # steep roll-off
        assert f(v, 3000) > f(v, 40) + 10                     # low cut
    assert f("4x12", 1000) != pytest.approx(f("1x12", 1000), abs=0.3)
    assert f("direct", 1000) == pytest.approx(0.0, abs=1.5)


def test_cab_matches_direct_convolution_with_ir():
    p = Cab(name="p", voicing="2x12", brightness=0.3)
    ir = cab_ir(SR, "2x12", 2048, 0.3)
    x = np.random.default_rng(0).standard_normal((1, 6000)) * 0.1
    y = run_blocks(p, x, 300)
    assert np.max(np.abs(y[0] - np.convolve(x[0], ir)[:6000])) < 1e-9
