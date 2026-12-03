"""The Render API, called in-process (no network)."""
import io
import json

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from api.main import app  # noqa: E402

client = TestClient(app)
SR = 44100


def wav_bytes(x, sr=SR):
    buf = io.BytesIO()
    sf.write(buf, x, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def tone(secs=1.0, f=220.0, amp=0.3):
    return amp * np.sin(2 * np.pi * f * np.arange(int(secs * SR)) / SR)


def read(resp):
    y, sr = sf.read(io.BytesIO(resp.content), always_2d=True)
    return y, sr


def post(files=None, **data):
    return client.post("/render", files=files, data={k: v if isinstance(v, str) else json.dumps(v) for k, v in data.items()})


def test_health_pedals_and_presets():
    assert client.get("/health").json()["ok"]
    types = {p["type"] for p in client.get("/pedals").json()}
    assert types == {"Gain", "Overdrive", "Fuzz", "Distortion", "Amp", "Delay", "Chorus", "Phaser", "Univibe",
                     "Reverb", "PitchShifter", "Octaver", "Tuner", "Looper"}
    od = next(p for p in client.get("/pedals").json() if p["type"] == "Overdrive")
    drive = next(q for q in od["params"] if q["name"] == "drive")
    assert drive["min"] == 0.0 and drive["max"] == 1.0
    assert set(client.get("/presets").json()) == {"clean", "crunch", "swirl", "fuzz_lead", "ambient"}


def test_demo_audio_is_a_wav():
    r = client.get("/demo-audio?bars=1")
    y, sr = read(r)
    assert r.status_code == 200 and sr == SR and y.shape[1] == 1 and len(y) > SR


def test_render_preset_returns_wav_with_headers():
    r = post(files={"file": ("in.wav", wav_bytes(tone()), "audio/wav")}, board={"preset": "crunch"}, tail_sec="1.0")
    assert r.status_code == 200
    y, sr = read(r)
    assert sr == SR and y.shape[0] == SR + SR and y.shape[1] == 2       # input + 1 s tail, stereo (reverb)
    assert np.isfinite(y).all() and np.abs(y).max() > 0.01
    assert float(r.headers["x-render-seconds"]) >= 0 and r.headers["x-channels"] == "2"


def test_render_without_a_file_uses_the_demo_riff():
    r = post(board={"pedals": [{"type": "Gain", "name": "g", "params": {"gain_db": 6.0}}]}, tail_sec="0")
    assert r.status_code == 200 and read(r)[0].shape[1] == 1


def test_starting_params_bypass_and_order_overrides():
    x = {"file": ("in.wav", wav_bytes(tone()), "audio/wav")}
    plain = read(post(files=x, board={"pedals": [{"type": "Gain", "name": "g"}]}, tail_sec="0"))[0]
    loud = read(post(files=x, board={"pedals": [{"type": "Gain", "name": "g"}], "params": {"g": {"gain_db": 6.0}}}, tail_sec="0"))[0]
    byp = read(post(files=x, board={"pedals": [{"type": "Gain", "name": "g", "params": {"gain_db": 6.0}}], "bypass": {"g": True}}, tail_sec="0"))[0]
    assert np.abs(loud).max() == pytest.approx(2 * np.abs(plain).max(), rel=0.02)
    assert np.allclose(byp, plain, atol=2e-4)
    swapped = post(files=x, board={"preset": "crunch", "order": ["amp", "od", "delay", "reverb"]}, tail_sec="0")
    assert swapped.status_code == 200


def test_events_change_parameters_over_time():
    x = {"file": ("in.wav", wav_bytes(tone(2.0)), "audio/wav")}
    ev = [{"time": 1.0, "action": ["param", "g", "gain_db", -40.0]}]
    y, _ = read(post(files=x, board={"pedals": [{"type": "Gain", "name": "g"}]}, events=ev, tail_sec="0"))
    first, second = np.abs(y[:SR // 2]).max(), np.abs(y[-SR // 2:]).max()
    assert second < 0.05 * first
    ev2 = [[0.5, ["bypass", "g", True]]]                                   # [time, action] pairs work too
    assert post(files=x, board={"pedals": [{"type": "Gain", "name": "g"}]}, events=ev2, tail_sec="0").status_code == 200


@pytest.mark.parametrize("kw,code", [
    (dict(board="{not json"), 400),
    (dict(board={"preset": "nope"}), 400),
    (dict(board={"pedals": [{"type": "Nope", "name": "x"}]}), 400),
    (dict(board={"preset": "clean", "params": {"nosuchpedal": {"a": 1}}}), 400),
    (dict(board={"preset": "clean", "params": {"amp": {"nosuchparam": 1}}}), 400),
    (dict(board={"preset": "clean", "order": ["amp"]}), 400),
    (dict(events=[{"time": 99.0, "action": ["param", "amp", "gain", 0.5]}]), 400),
    (dict(events=[{"time": 0.1, "action": ["param", "nosuchpedal", "gain", 0.5]}]), 400),
    (dict(events=[{"time": 0.1}]), 400),
    (dict(tail_sec="99"), 400),
    (dict(block="100"), 400),
])
def test_bad_input_gives_400(kw, code):
    r = post(files={"file": ("in.wav", wav_bytes(tone()), "audio/wav")}, **{"board": {"preset": "clean"}, **kw})
    assert r.status_code == code, r.text


def test_rejects_unreadable_and_too_long_audio(monkeypatch):
    assert post(files={"file": ("in.wav", b"not audio", "audio/wav")}).status_code == 400
    import api.main as m
    monkeypatch.setattr(m, "MAX_SECONDS", 0.5)
    assert post(files={"file": ("in.wav", wav_bytes(tone(1.0)), "audio/wav")}).status_code == 413


def test_stereo_input_and_cors_header():
    st = np.stack([tone(), tone(f=330.0)], axis=1)
    r = client.post("/render", files={"file": ("in.wav", wav_bytes(st), "audio/wav")},
                    data={"board": json.dumps({"pedals": [{"type": "Gain", "name": "g"}]}), "tail_sec": "0"},
                    headers={"Origin": "https://example.lovable.app"})
    assert r.status_code == 200 and read(r)[0].shape[1] == 2
    assert r.headers["access-control-allow-origin"] == "*"


def test_render_with_spectrograms_returns_wav_and_two_comparable_spectrograms():
    x = tone(2.0, f=1000.0, amp=0.3)
    r = client.post("/render-with-spectrograms", files={"file": ("in.wav", wav_bytes(x), "audio/wav")},
                    data={"board": json.dumps({"pedals": [{"type": "Overdrive", "name": "od", "params": {"drive": 0.9}}]}),
                          "tail_sec": "0", "hop_seconds": "0.2"})
    assert r.status_code == 200
    j = r.json()
    import base64
    y, sr = sf.read(io.BytesIO(base64.b64decode(j["wav_base64"])), always_2d=True)
    assert sr == SR and len(y) == len(x) and j["sample_rate"] == SR
    sp = j["spectrograms"]
    f = np.array(sp["freqs_hz"])
    assert len(f) == 64 and (np.diff(f) > 0).all() and sp["db_range"] == [-100, -10]
    o, p = np.array(sp["original"]["db"]), np.array(sp["processed"]["db"])
    assert o.shape == p.shape == (64, len(sp["original"]["times"])) and o.shape[1] >= 9
    mid = o.shape[1] // 2
    assert abs(f[np.argmax(o[:, mid])] - 1000.0) < 100.0                         # the 1 kHz sine, at the right level
    assert o[:, mid].max() == pytest.approx(20 * np.log10(0.3), abs=2.5)
    h3 = np.argmin(abs(f - 3000.0))
    assert p[h3, mid] > o[h3, mid] + 15                                           # overdrive adds a 3rd harmonic
    assert client.post("/render-with-spectrograms", data={"hop_seconds": "5"}).status_code == 400
