"""The live control server, called in-process with no sound card (the host is built but never started)."""
import pytest

pytest.importorskip("fastapi")
from fastapi.testclient import TestClient  # noqa: E402

from pedalboard2.live_server import create_app  # noqa: E402
from pedalboard2.realtime import RealtimeHost, load_board  # noqa: E402

SR, BLOCK = 48000, 128


@pytest.fixture()
def client():
    host = RealtimeHost(load_board("crunch", SR, BLOCK), SR, BLOCK)
    return TestClient(create_app(host, "crunch"))


def pedal(c, name):
    return next(p for p in c.get("/live/board").json()["pedals"] if p["name"] == name)


def value(c, pedal_name, param):
    return next(q for q in pedal(c, pedal_name)["params"] if q["name"] == param)["value"]


def test_health_and_board(client):
    h = client.get("/live/health").json()
    assert h == {"ok": True, "audio": False, "sr": SR, "block": BLOCK, "preset": "crunch"}
    b = client.get("/live/board").json()
    assert b["preset"] == "crunch" and b["pedals"]
    p = b["pedals"][0]
    assert {"name", "type", "bypass", "params"} <= set(p)
    assert {"name", "value", "default", "min", "max", "unit", "log"} <= set(p["params"][0])


def test_param_is_applied_and_clamped(client):
    name = next(p["name"] for p in client.get("/live/board").json()["pedals"] if p["type"] == "Overdrive")
    r = client.post("/live/param", json={"pedal": name, "param": "drive", "value": 0.25})
    assert r.status_code == 200 and r.json() == {"ok": True, "value": 0.25}
    assert value(client, name, "drive") == 0.25
    hi = client.post("/live/param", json={"pedal": name, "param": "drive", "value": 99}).json()["value"]
    assert hi == next(q for q in pedal(client, name)["params"] if q["name"] == "drive")["max"]


def test_bypass(client):
    name = client.get("/live/board").json()["pedals"][0]["name"]
    assert client.post("/live/bypass", json={"pedal": name, "bypass": True}).status_code == 200
    assert pedal(client, name)["bypass"] is True


def test_bad_requests(client):
    name = client.get("/live/board").json()["pedals"][0]["name"]
    assert client.post("/live/param", json={"pedal": "nope", "param": "x", "value": 1}).status_code == 404
    assert client.post("/live/param", json={"pedal": name, "param": "nope", "value": 1}).status_code == 404
    assert client.post("/live/param", json={"pedal": name, "param": client.get("/live/board").json()["pedals"][0]["params"][0]["name"], "value": "loud"}).status_code == 422
    assert client.post("/live/bypass", json={"pedal": "nope", "bypass": True}).status_code == 404
    assert client.post("/live/preset", json={"name": "nope"}).status_code == 404


def test_choice_param_rejects_unknown_choice(client):
    for p in client.get("/live/board").json()["pedals"]:
        for q in p["params"]:
            if q.get("choices"):
                ok = client.post("/live/param", json={"pedal": p["name"], "param": q["name"], "value": q["choices"][-1]})
                assert ok.status_code == 200
                bad = client.post("/live/param", json={"pedal": p["name"], "param": q["name"], "value": "no-such-choice"})
                assert bad.status_code == 422
                return
    pytest.skip("no choice parameter on this preset")


def test_preset_swap(client):
    presets = client.get("/live/presets").json()
    assert "clean" in presets["presets"] and presets["current"] == "crunch"
    b = client.post("/live/preset", json={"name": "clean"}).json()
    assert b["preset"] == "clean"
    assert client.get("/live/health").json()["preset"] == "clean"


def test_status(client):
    s = client.get("/live/status").json()
    assert s["audio"] is False and s["block"] == BLOCK and s["errors"] == 0


def test_websocket(client):
    name = client.get("/live/board").json()["pedals"][0]["name"]
    with client.websocket_connect("/live/ws") as ws:
        ws.send_json({"type": "bypass", "pedal": name, "bypass": True})
        assert ws.receive_json() == {"ok": True}
        ws.send_json({"type": "bypass", "pedal": "nope", "bypass": True})
        assert ws.receive_json()["ok"] is False
        ws.send_json({"type": "dance"})
        assert ws.receive_json()["ok"] is False
        ws.send_json({"type": "param"})                       # missing fields must not kill the socket
        assert ws.receive_json()["ok"] is False
        ws.send_json({"type": "bypass", "pedal": name, "bypass": False})
        assert ws.receive_json() == {"ok": True}
    assert pedal(client, name)["bypass"] is False


def test_cors_allows_the_dev_origin(client):
    r = client.options("/live/param", headers={"Origin": "http://localhost:5173",
                                               "Access-Control-Request-Method": "POST",
                                               "Access-Control-Request-Headers": "content-type"})
    assert r.headers["access-control-allow-origin"] == "http://localhost:5173"


def test_events_reach_the_audio_callback(client):
    """With a running stream the commands go through the host queue; drain it by calling the callback directly."""
    import numpy as np
    host = client.app.state.control.host
    ctl = client.app.state.control
    host.stream = object()                                    # pretend a stream is running
    try:
        name = next(p["name"] for p in client.get("/live/board").json()["pedals"] if p["type"] == "Overdrive")
        client.post("/live/param", json={"pedal": name, "param": "drive", "value": 0.4})
        assert ctl.board.find(name).params["drive"].value != 0.4        # queued, not yet applied
        indata = np.zeros((BLOCK, 1), dtype=np.float32)
        outdata = np.zeros((BLOCK, 2), dtype=np.float32)
        host.callback(indata, outdata, BLOCK, None, None)
        assert ctl.board.find(name).params["drive"].value == 0.4
    finally:
        host.stream = None
