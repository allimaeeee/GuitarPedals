import os
import select
import subprocess
import sys
import time

import numpy as np
import pytest

from pedalboard.realtime import RealtimeHost
from pedalboard.tui import EFFECT_ORDER, Browser, describe, pretty
from pedalboard.core import REGISTRY

from .conftest import SR


@pytest.fixture(autouse=True)
def _strict(monkeypatch):
    monkeypatch.setattr(Browser, "strict", True)


@pytest.fixture
def b():
    return Browser(sr=SR, block=128, start_effect="Gain")


def test_every_registered_effect_is_in_the_list_and_has_a_name_and_description():
    assert set(EFFECT_ORDER) <= set(REGISTRY)
    assert pretty("NoiseGate") == "Noise Gate" and pretty("EQ") == "EQ" and pretty("DIBox") == "DI Box"
    assert pretty("PitchShifter") == "Pitch Shifter"
    for name in EFFECT_ORDER:
        summary, body = describe(REGISTRY[name])
        assert summary and len(body) > 30, name


def test_arrows_cycle_through_every_pedal_and_wrap(b):
    seen = [b.title]
    for _ in range(len(EFFECT_ORDER)):
        b.step(+1); b.commit(); seen.append(b.title)
    assert seen[0] == seen[-1] == "Gain" and len(set(seen)) == len(EFFECT_ORDER)       # full circle
    assert seen[1] == "Overdrive"
    b.step(-1); b.commit()
    assert b.title == "Looper"                                                           # wraps backwards
    assert type(b.board.pedals[0]).__name__ == "Looper" and b.position == (len(EFFECT_ORDER), len(EFFECT_ORDER))


def test_each_effect_builds_and_processes_audio(b):
    x = 0.2 * np.sin(2 * np.pi * 220 * np.arange(1024) / SR)[None]
    for i in range(len(EFFECT_ORDER)):
        b.choose_effect(i); b.commit()
        y = b.board.process(x[:, :128])
        assert np.isfinite(y).all() and y.shape[1] == 128, EFFECT_ORDER[i]


def test_choose_from_list_and_debounce(b):
    b.choose_effect(EFFECT_ORDER.index("Reverb"))
    assert b.title == "Reverb" and b.dirty
    assert type(b.board.pedals[0]).__name__ == "Gain"            # not built until commit()
    assert b.commit() and type(b.board.pedals[0]).__name__ == "Reverb" and not b.commit()


def test_parameter_select_adjust_reset_and_bypass():
    b = Browser(sr=SR, block=128, start_effect="Fuzz")
    ped = b.current()
    assert list(ped.params)[b.pidx] == "fuzz"
    d0 = ped.params["fuzz"].value
    b.adjust(+1); b.adjust(+1)
    assert ped.params["fuzz"].value == pytest.approx(d0 + 2 * 1.0 / 40)
    b.adjust(+1, steps=100)
    assert ped.params["fuzz"].value == 1.0                         # clamps at max
    b.reset_param()
    assert ped.params["fuzz"].value == d0
    b.select_param(+1)
    assert list(ped.params)[b.pidx] == "bias"
    b.select_param(-1); b.select_param(-1)
    assert list(ped.params)[b.pidx] == list(ped.params)[-1]        # wraps
    assert not ped.bypass
    b.toggle_bypass()
    assert ped.bypass
    b.toggle_bypass()
    assert not ped.bypass


def test_choice_and_log_parameters():
    b = Browser(sr=SR, start_effect="Distortion")
    ped = b.current()
    b.pidx = list(ped.params).index("mode")
    b.adjust(+1)
    assert ped.params["mode"].value == "modern"
    b.adjust(+1)
    assert ped.params["mode"].value == "vintage"                    # cycles
    b2 = Browser(sr=SR, start_effect="Delay")
    f = b2.current(); b2.pidx = list(f.params).index("lp_hz")
    c0 = f.params["lp_hz"].value
    b2.adjust(+1)
    assert f.params["lp_hz"].value == pytest.approx(c0 * (18000 / 300) ** (1 / 40))   # multiplicative step


def test_board_mode_walks_the_preset_chain():
    b = Browser(sr=SR, start_effect="Gain")
    b.load_preset("crunch"); b.commit()
    names = [type(p).__name__ for p in b.board.pedals]
    assert b.mode == "board" and names[:3] == ["NoiseGate", "Compressor", "Overdrive"]
    assert b.title == "Noise Gate" and b.position == (1, len(names))
    b.step(+1); b.step(+1)
    assert b.title == "Overdrive" and b.current() is b.board.pedals[2]
    b.toggle_bypass()
    assert b.board.pedals[2].bypass
    for _ in range(len(names)):
        b.step(+1)
    assert b.title == "Overdrive"                                    # full circle
    b.switch_mode(); b.commit()
    assert b.mode == "pedal" and len(b.board.pedals) == 1


def test_screen_text_shows_name_instructions_and_fits():
    b = Browser(sr=SR, start_effect="Fuzz")
    for w, h in [(100, 40), (80, 24), (60, 16)]:
        lines = b.main_lines(w, h)
        text = "\n".join(t for _, t in lines)
        assert len(lines) == h and all(len(t) <= w for _, t in lines)
        assert "FUZZ" in text and "pedal 3 of 14" in text and "fuzz" in text.lower()
    full = "\n".join(t for _, t in b.main_lines(100, 40))
    assert "[Fuzz]" in full and "bypass: off" in full and "<-/->: pedal" in full and "l: list" in full
    conn = "\n".join(t for _, t in b.connect_lines(120))
    for needle in ("INPUT 1", "HEADPHONES", "48000", "Input", "Output", "Enter: start audio"):
        assert needle in conn
    assert all(len(t) <= 60 for _, t in b.connect_lines(60))


def test_tuner_and_looper_show_extra_info():
    b = Browser(sr=SR, start_effect="Tuner")
    x = 0.3 * np.sin(2 * np.pi * 440 * np.arange(SR) / SR)[None]
    for s in range(0, SR - 127, 128):
        b.board.process(x[:, s:s + 128])
    assert any("A4" in t for _, t in b.main_lines(100, 40))
    b = Browser(sr=SR, start_effect="Looper")
    assert any("Loop:" in t for _, t in b.main_lines(100, 40))


def test_with_a_live_host_changes_go_through_the_queue_and_board_swaps_click_free():
    b = Browser(sr=SR, block=128, start_effect="Gain")
    b.host = RealtimeHost(b.board, SR, 128)                          # not started: we drive the callback ourselves
    x = np.full((128, 1), 0.1, dtype=np.float32)
    out = np.zeros((128, 2), dtype=np.float32)

    def pump(n=60):
        for _ in range(n):
            b.host.callback(x, out, 128, None, None)
    pump(5)
    b.adjust(+1, steps=3)                                            # gain_db +3 steps = +7.2 dB (queued, not yet applied)
    pump(80)
    assert out[-1, 0] == pytest.approx(0.1 * 10 ** (b.current().params["gain_db"].value / 20), rel=1e-3)
    b.step(+1)                                                       # Overdrive
    b.commit()                                                       # builds + queues the new board
    pump(20)
    assert type(b.host.board.pedals[0]).__name__ == "Overdrive" and b.host.stats.errors == 0
    assert b.status_line().startswith("AUDIO: LIVE")
    assert Browser(sr=SR).status_line().startswith("AUDIO: OFF")


# ---- real terminal smoke test: arrow keys through curses ------------------------------------------
def _pty_session(keys, secs=2.5, extra=("--no-audio", "--start", "Gain")):
    pty = pytest.importorskip("pty")
    master, slave = pty.openpty()
    env = dict(os.environ, TERM="xterm", PYTHONPATH=os.getcwd(), LINES="30", COLUMNS="100")
    import fcntl, struct, termios
    fcntl.ioctl(slave, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
    p = subprocess.Popen([sys.executable, "-m", "pedalboard.tui", *extra], stdin=slave, stdout=slave, stderr=slave,
                         env=env, close_fds=True)
    os.close(slave)
    buf = b""

    def drain(t):
        nonlocal buf
        end = time.time() + t
        while time.time() < end:
            r, _, _ = select.select([master], [], [], 0.1)
            if r:
                try:
                    buf += os.read(master, 65536)
                except OSError:
                    return
    drain(1.2)
    for k in keys:
        os.write(master, k)
        drain(0.35)
    drain(0.3)
    os.write(master, b"q")
    drain(0.5)
    try:
        p.wait(timeout=5)
    except subprocess.TimeoutExpired:
        p.kill()
    os.close(master)
    return buf.decode("utf-8", "ignore"), p.returncode


def test_tui_in_a_real_terminal_arrow_keys_change_the_pedal():
    out, rc = _pty_session([b"\x1bOC", b"\x1bOC", b"\x1bOD"])        # right, right, left (application-mode arrows)
    assert rc == 0
    assert "GAIN" in out and "OVERDRIVE" in out and "FUZZ" in out
    assert out.index("GAIN") < out.index("OVERDRIVE") < out.index("FUZZ")


def test_tui_list_chooser_and_connect_screen_in_a_real_terminal():
    out, rc = _pty_session([b"l", b"\x1bOB", b"\x1bOB", b"\r", b"c"])  # open list, down, down, Enter, connect screen
    assert rc == 0
    assert "Choose a pedal effect" in out and "FUZZ" in out      # list shown, then Fuzz selected
    assert "CONNECT YOUR GUITAR" in out and "HEADPHONES" in out
    out, rc = _pty_session([], extra=("--start", "Gain"))              # starts on the connect screen when audio is wanted
    assert "CONNECT YOUR GUITAR" in out and "INPUT 1" in out
