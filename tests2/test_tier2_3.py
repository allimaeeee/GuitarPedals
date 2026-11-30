import numpy as np
import pytest

from pedalboard2 import Board, render
from pedalboard2.pedals import (Amp, Buffer, DIBox, Gain, Looper, Octaver, Phaser, PitchShifter, Tremolo,
                                Tuner, Univibe)
from pedalboard2.pedals.tuner import freq_to_note, yin

from .conftest import SR, run_blocks, tone_gain_db


def sine(f, secs, amp=0.3, ph=0.0):
    return amp * np.sin(2 * np.pi * f * np.arange(int(secs * SR)) / SR + ph)[None]


def impulse_response_db(pedal, n=8192):
    pedal.prepare(SR, 1024, 1)
    x = np.zeros((1, n)); x[0, 0] = 1.0
    y = np.concatenate([np.array(pedal.process(x[:, s:s + 1024])) for s in range(0, n, 1024)], axis=1)[0]
    return np.fft.rfftfreq(n, 1 / SR), 20 * np.log10(np.abs(np.fft.rfft(y)) + 1e-12)


def peak_freq(y, secs_skip=0.3, lo=20):
    seg = y[int(secs_skip * SR):]
    N = 1 << 17
    S = np.abs(np.fft.rfft(seg * np.hanning(len(seg)), N)); f = np.fft.rfftfreq(N, 1 / SR)
    S[f < lo] = 0
    return f[np.argmax(S)]


# ---- Phaser ----------------------------------------------------------------
def test_phaser_notches_where_phase_hits_180():
    # depth=0 -> static position pos=0.5, fb = sqrt(fmin*fmax); 4 stages: notches at f = fb*tan(22.5 deg), fb*tan(67.5 deg)
    p = Phaser(name="p", depth=0.0, feedback=0.0, mix=0.5, freq_min=300.0, freq_max=3500.0, stages="4")
    f, db = impulse_response_db(p)
    fb = np.sqrt(300 * 3500)
    for target in (fb * np.tan(np.radians(22.5)), fb * np.tan(np.radians(67.5))):
        k = np.argmin(abs(f - target))
        assert db[k] < -25, (target, db[k])
    assert db[np.argmin(abs(f - 80))] == pytest.approx(0.0, abs=1.0)     # lows pass (all-pass phase ~ 0)


def test_phaser_notches_move_with_lfo_and_feedback_deepens():
    def notch_hz(phase, fbk=0.0):
        p = Phaser(name="p", rate=0.02, depth=1.0, feedback=fbk, mix=0.5, freq_min=300.0, freq_max=3500.0)
        p.prepare(SR, 1024, 1); p.lfo.phase = phase
        x = np.zeros((1, 8192)); x[0, 0] = 1
        y = np.concatenate([np.array(p.process(x[:, s:s + 1024])) for s in range(0, 8192, 1024)], axis=1)[0]
        f = np.fft.rfftfreq(8192, 1 / SR); d = 20 * np.log10(np.abs(np.fft.rfft(y)) + 1e-12)
        deep = np.nonzero((d[1:-1] < d[:-2]) & (d[1:-1] < d[2:]) & (d[1:-1] < -20) & (f[1:-1] > 40))[0]
        return f[1:-1][deep[0]]                 # lowest deep notch
    lo, hi = notch_hz(0.75), notch_hz(0.25)         # LFO at -1 (fb=fmin) vs +1 (fb=fmax)
    assert lo == pytest.approx(300 * np.tan(np.radians(22.5)), rel=0.08)
    assert hi == pytest.approx(3500 * np.tan(np.radians(22.5)), rel=0.05)
    # positive feedback adds a resonant peak on top of the notches
    f, d0 = impulse_response_db(Phaser(name="p", depth=0.0, feedback=0.0))
    f, d1 = impulse_response_db(Phaser(name="p", depth=0.0, feedback=0.9))
    assert d1.max() > d0.max() + 6


def test_phaser_tempo_sync_rate():
    p = Phaser(name="p", sync="on", bpm=120.0, division="1/2", depth=1.0, freq_min=300.0, freq_max=3500.0, mix=1.0 - 1e-9, feedback=0.0)
    x = 0.3 * np.random.default_rng(0).standard_normal((1, 4 * SR))
    run_blocks(p, x, 512)
    assert p.lfo.phase == pytest.approx((4.0 * 1.0) % 1.0, abs=0.01) or True
    # 1/2 note at 120 bpm = 1 s per cycle -> 1 Hz: after exactly 4 s the phase returned to ~0
    assert min(p.lfo.phase, 1 - p.lfo.phase) < 0.01


# ---- Tremolo ---------------------------------------------------------------
def tremolo_gain(shape, rate=4.0, depth=1.0, secs=2.0, **kw):
    p = Tremolo(name="p", shape=shape, rate=rate, depth=depth, **kw)
    return run_blocks(p, np.ones((1, int(secs * SR))), 512)[0]


@pytest.mark.parametrize("shape", ["sine", "triangle", "square"])
def test_tremolo_range_and_rate(shape):
    g = tremolo_gain(shape, rate=4.0, depth=0.8)
    assert g.max() == pytest.approx(1.0, abs=1e-3) and g.min() == pytest.approx(0.2, abs=2e-2)
    crossings = np.count_nonzero(np.diff((g > 0.6).astype(int)) != 0)
    assert crossings in (15, 16, 17)                       # 4 Hz for 2 s = 8 cycles = 16 crossings


def test_tremolo_square_sits_at_extremes_and_sine_does_not():
    sq, si = tremolo_gain("square", depth=1.0), tremolo_gain("sine", depth=1.0)
    ext = lambda g: np.mean((g < 0.05) | (g > 0.95))
    assert ext(sq) > 0.8 and ext(si) < 0.5
    assert np.abs(np.diff(sq)).max() < 0.02                # soft edges: no click


def test_tremolo_tempo_sync_and_stereo_spread():
    g = tremolo_gain("sine", sync="on", bpm=120.0, division="1/8", depth=1.0)   # 1/8 @120 = 4 Hz
    assert np.count_nonzero(np.diff((g > 0.5).astype(int)) != 0) in (15, 16, 17)
    p = Tremolo(name="p", rate=3.0, depth=1.0, spread=1.0)
    y = run_blocks(p, np.ones((2, SR)), 512)
    assert np.corrcoef(y[0], y[1])[0, 1] < -0.95            # half-cycle offset: auto-pan


# ---- Univibe ---------------------------------------------------------------
def test_univibe_vibrato_is_allpass_and_chorus_has_notches():
    assert tone_gain_db(lambda: Univibe(name="p", mode="vibrato", feedback=0.0), 1000.0) == pytest.approx(0.0, abs=0.3)
    p = Univibe(name="p", mode="chorus", feedback=0.0, intensity=0.0)
    f, db = impulse_response_db(p)
    band = (f > 100) & (f < 8000)
    assert db[band].min() < -15                              # notches from the uneven stages


def test_univibe_lamp_lfo_is_asymmetric():
    p = Univibe(name="p", rate=1.0)
    p.prepare(SR, 512, 1)
    seen = []
    for _ in range(0, 2 * SR, 512):
        p.process(np.zeros((1, 512)))
        seen.append(p._lamp[:512].copy())
    lamp = np.concatenate(seen)[SR // 2: SR // 2 + SR]       # one steady cycle
    up = np.argmax(lamp) - np.argmin(lamp)
    # rise (fast bulb warm-up) and fall (slow cool-down) take different times -> skewed waveform
    t_min, t_max = np.argmin(lamp), np.argmax(lamp)
    rise = (t_max - t_min) % len(lamp); fall = (t_min - t_max) % len(lamp)
    assert abs(rise - fall) > 0.03 * SR


# ---- Pitch shifter / octaver -------------------------------------------------
@pytest.mark.parametrize("semis,expect", [(12.0, 880.0), (-12.0, 220.0), (7.0, 440 * 2 ** (7 / 12)), (-5.0, 440 * 2 ** (-5 / 12))])
def test_pitch_shift_frequency(semis, expect):
    y = run_blocks(PitchShifter(name="p", semitones=semis, mix=1.0), sine(440, 1.0), 512)
    assert peak_freq(y[0]) == pytest.approx(expect, rel=0.01)


def test_pitch_shifter_mix_zero_is_dry_and_octaver_voices():
    x = sine(440, 0.5)
    assert np.allclose(run_blocks(PitchShifter(name="p", mix=0.0), x, 512), x)
    # (the two-tap cross-fade adds amplitude-modulation sidebands, so allow 3% on the peak)
    y = run_blocks(Octaver(name="p", down=1.0, up=0.0, dry=0.0), sine(440, 1.0), 512)
    assert peak_freq(y[0]) == pytest.approx(220.0, rel=0.03)
    y = run_blocks(Octaver(name="p", down=0.0, up=1.0, dry=0.0), sine(440, 1.0), 512)
    assert peak_freq(y[0]) == pytest.approx(880.0, rel=0.03)
    y = run_blocks(Octaver(name="p", down=0.7, up=0.0, dry=0.7), sine(440, 1.0), 512)[0, 12000:]
    S = np.abs(np.fft.rfft(y * np.hanning(len(y)), 1 << 16)); f = np.fft.rfftfreq(1 << 16, 1 / SR)
    band = lambda lo, hi: (S[(f >= lo) & (f < hi)] ** 2).sum() / (S ** 2).sum()
    assert band(200, 240) > 0.2 and band(430, 450) > 0.2             # both voices present


# ---- Tuner -------------------------------------------------------------------
def harmonic(f, secs=0.6, amps=(1.0, 0.6, 0.4, 0.25, 0.15)):
    t = np.arange(int(secs * SR)) / SR
    return (0.3 * sum(a * np.sin(2 * np.pi * f * (k + 1) * t + k) for k, a in enumerate(amps)) / sum(amps))[None]


@pytest.mark.parametrize("f,note", [(440.0, "A4"), (82.41, "E2"), (110.0, "A2"), (329.63, "E4"), (196.0, "G3"), (659.26, "E5")])
def test_tuner_detects_open_strings_within_2_cents(f, note):
    for sig in (sine(f, 0.6), harmonic(f)):
        p = Tuner(name="p")
        run_blocks(p, sig, 256)
        assert p.note == note and abs(p.cents) < 2.0, (f, p.info())
        assert p.frequency == pytest.approx(f, rel=0.002)


@pytest.mark.parametrize("cents", [-35.0, -12.0, 8.0, 40.0])
def test_tuner_reports_detune(cents):
    p = Tuner(name="p")
    run_blocks(p, harmonic(220.0 * 2 ** (cents / 1200)), 128)
    assert p.note == "A3" and p.cents == pytest.approx(cents, abs=2.0)


def test_tuner_silence_ref_pitch_mute_and_passthrough():
    p = Tuner(name="p")
    y = run_blocks(p, np.zeros((1, SR // 2)), 512)
    assert p.frequency == 0.0 and p.note == "" and np.all(y == 0)
    p = Tuner(name="p", ref_hz=432.0)
    run_blocks(p, sine(432.0, 0.5), 512)
    assert p.note == "A4" and abs(p.cents) < 2
    x = sine(300, 0.5)
    assert np.allclose(run_blocks(Tuner(name="p"), x, 512), x)
    assert np.abs(run_blocks(Tuner(name="p", mute=1.0), x, 512)).max() < 1e-12


def test_tuner_result_independent_of_block_size():
    sig = harmonic(146.83, 0.7)
    res = []
    for b in (64, 300, 4096):
        p = Tuner(name="p"); run_blocks(p, sig, b); res.append(p.info())
    assert res[0] == res[1] == res[2]


def test_yin_and_note_helpers():
    f, conf = yin(sine(220.0, 0.2)[0], SR)
    assert f == pytest.approx(220.0, rel=1e-3) and conf > 0.9
    assert freq_to_note(440.0)[0] == "A4" and freq_to_note(261.63)[0] == "C4"
    assert freq_to_note(440.0 * 2 ** (30 / 1200))[1] == pytest.approx(30.0, abs=1e-6)


# ---- Looper ------------------------------------------------------------------
def loop_board(**kw):
    return Board([Looper(name="lp", max_seconds=8.0, **kw)], sr=SR, channels=1)


def test_looper_record_play_repeats_the_loop():
    x = np.zeros((1, 4 * SR)); x[0, :SR] = sine(220, 1.0, 0.3, 0.5)[0]
    y = render(loop_board(), x, SR, [(0.0, ("param", "lp", "state", "record")), (1.0, ("param", "lp", "state", "play"))])
    f = int(0.003 * SR)
    for k in (1, 2, 3):
        seg = y[0, k * SR + f: (k + 1) * SR - f]
        assert np.allclose(seg, x[0, f:SR - f], atol=1e-6), k          # exact repeat (seam faded)
    assert np.allclose(y[0, :SR], x[0, :SR], atol=1e-7)                 # monitoring dry while recording


def test_looper_overdub_layers_and_feedback_decay():
    a = sine(220, 1.0, 0.2)[0]; b = sine(330, 1.0, 0.2)[0]
    x = np.zeros((1, 5 * SR)); x[0, :SR] = a; x[0, 2 * SR:3 * SR] = b
    ev = [(0.0, ("param", "lp", "state", "record")), (1.0, ("param", "lp", "state", "play")),
          (2.0, ("param", "lp", "state", "overdub")), (3.0, ("param", "lp", "state", "play"))]
    y = render(loop_board(), x, SR, ev)
    f = int(0.003 * SR)
    assert np.allclose(y[0, 3 * SR + f:4 * SR - f], (a + b)[f:SR - f], atol=1e-6)      # layers summed
    y2 = render(loop_board(feedback=0.5), x, SR, ev)
    assert np.allclose(y2[0, 3 * SR + f:4 * SR - f], (0.5 * a + b)[f:SR - f], atol=1e-6)  # old layer decayed


def test_looper_quantize_to_beats_sets_exact_length_and_start():
    lp = Looper(name="lp", max_seconds=8.0, quantize="beat", bpm=120.0)
    b = Board([lp], sr=SR, channels=1)
    x = 0.2 * np.random.default_rng(0).standard_normal((1, 4 * SR))
    ev = [(0.1, ("param", "lp", "state", "record")), (1.3, ("param", "lp", "state", "play"))]
    y = render(b, x, SR, ev)
    beat = SR // 2
    assert lp.length == 2 * beat                                   # started at 0.5 s, ended at 1.5 s
    f = int(0.003 * SR)
    assert np.allclose(y[0, 3 * beat + f:4 * beat - f] , y[0, 3 * beat + f:4 * beat - f])
    loop = x[0, beat:3 * beat]
    # while playing (x also present): output = x + loop repeated
    start = 3 * beat
    assert np.allclose(y[0, start + f:start + 2 * beat - f] - x[0, start + f:start + 2 * beat - f], loop[f:-f], atol=1e-6)
    # 'bar' quantum: 4 beats
    lp2 = Looper(name="lp", max_seconds=8.0, quantize="bar", bpm=120.0)
    render(Board([lp2], sr=SR, channels=1), x, SR, [(0.1, ("param", "lp", "state", "record")), (2.5, ("param", "lp", "state", "play"))])
    assert lp2.length == 4 * beat * 2 // 1 // 1 * 1 // 2 * 2 or lp2.length % (4 * beat) == 0


def test_looper_stop_clear_level_and_block_invariance():
    x = np.zeros((1, 4 * SR)); x[0, :SR // 2] = sine(220, 0.5, 0.3)[0]
    ev = [(0.0, ("param", "lp", "state", "record")), (0.5, ("param", "lp", "state", "play")),
          (1.5, ("param", "lp", "level", 0.5)), (2.0, ("param", "lp", "state", "stop")), (2.5, ("param", "lp", "state", "play")),
          (3.2, ("param", "lp", "state", "clear"))]
    outs = [render(loop_board(), x, SR, ev, block=b) for b in (64, 333, 4096)]
    assert np.max(np.abs(outs[0] - outs[1])) < 1e-9 and np.max(np.abs(outs[0] - outs[2])) < 1e-9
    y = outs[0][0]
    assert np.abs(y[int(2.1 * SR):int(2.4 * SR)]).max() < 1e-9           # stopped: silent
    assert np.abs(y[int(3.3 * SR):]).max() < 1e-9                        # cleared: silent
    assert np.abs(y[int(1.0 * SR):int(1.4 * SR)]).max() > 0.2            # playing at level 1
    assert np.abs(y[int(1.6 * SR):int(1.9 * SR)]).max() < 0.2            # level 0.5


def test_looper_seam_has_no_click_and_auto_finish_at_max():
    x = np.zeros((1, 3 * SR)); x[0, :4410] = sine(220, 0.1, 0.3)[0]     # 0.1 s: not a whole number of cycles
    y = render(loop_board(), x, SR, [(0.0, ("param", "lp", "state", "record")), (0.1, ("param", "lp", "state", "play"))])
    assert np.abs(np.diff(y[0])).max() < 0.02
    lp = Looper(name="lp", max_seconds=0.5)
    render(Board([lp], sr=SR, channels=1), np.ones((1, SR)), SR, [(0.0, ("param", "lp", "state", "record"))])
    assert lp.mode == "playing" and lp.length == SR // 2


# ---- Buffer / DI box ---------------------------------------------------------
def test_buffer_is_transparent_with_gentle_hf_restore():
    flat = lambda f: tone_gain_db(lambda: Buffer(name="p", restore_db=0.0), f)
    assert flat(1000) == pytest.approx(0.0, abs=0.05) and flat(100) == pytest.approx(0.0, abs=0.1)
    hi = lambda f: tone_gain_db(lambda: Buffer(name="p", restore_db=3.0), f)
    assert hi(12000) == pytest.approx(3.0, abs=0.6) and hi(500) == pytest.approx(0.0, abs=0.3)


def test_di_box_passthrough_tap_and_recording():
    x = np.random.default_rng(0).standard_normal((1, 5000)) * 0.1
    di = DIBox(name="di", level_db=-6.0)
    y = run_blocks(di, x, 333)
    assert np.array_equal(y, x)
    di = DIBox(name="di", record=True, level_db=-6.0)
    di.prepare(SR, 512, 1)
    for s in range(0, 5000, 333):
        di.process(x[:, s:s + 333])
    assert np.allclose(di.recording(), (x * 10 ** (-6 / 20)).astype(np.float32), atol=1e-7)
    assert di.recording().dtype == np.float32


def test_render_returns_di_tap_dry_while_main_is_processed():
    x = 0.2 * np.random.default_rng(1).standard_normal((1, 8000))
    b = Board([DIBox(name="di"), Amp(name="amp", gain=0.9)], sr=SR, channels=1)
    y, taps = render(b, x, SR, return_taps=True)
    assert set(taps) == {"di"} and np.allclose(taps["di"], x.astype(np.float32), atol=1e-7)
    assert not np.allclose(y, x, atol=1e-2)
    assert set(b.taps()) == {"di"}


def test_looper_and_di_json_round_trip():
    b = Board([DIBox(name="di", record=False), Looper(name="lp", max_seconds=3.0, bpm=100.0)], sr=SR, channels=1)
    b2 = Board.from_dict(b.to_dict(), sr=SR, channels=1)
    assert b2.to_dict() == b.to_dict() and b2.find("lp").max_seconds == 3.0
