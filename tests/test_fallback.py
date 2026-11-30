"""The pure-Python path (no numba) must give the same output as the JIT path."""
import os
import subprocess
import sys
import textwrap

import numpy as np
import pytest

SCRIPT = textwrap.dedent("""
    import sys, numpy as np
    from pedalboard import Board, render
    from pedalboard.dsp._jit import HAVE_NUMBA
    from pedalboard.pedals import *
    t = np.arange(3000) / 44100
    x = (0.3 * np.sin(2*np.pi*220*t) * np.exp(-3*t))
    pedals = [NoiseGate(name="g"), Compressor(name="c"), Wah(name="w", mode="envelope"), Overdrive(name="o"),
              Amp(name="a"), Cab(name="cab"), EQ(name="e", b2_gain=5.0), Filter(name="f", resonance=3.0), Chorus(name="ch"),
              Delay(name="d"), Reverb(name="r")]
    y = render(Board(pedals, sr=44100, channels=1), x, 44100, block=256)
    np.save(sys.argv[1], y); print(HAVE_NUMBA)
""")


def _run(tmp_path, nonumba):
    env = dict(os.environ, PYTHONPATH=os.getcwd(), PEDALBOARD_NO_NUMBA="1" if nonumba else "0")
    out = tmp_path / ("a.npy" if nonumba else "b.npy")
    r = subprocess.run([sys.executable, "-c", SCRIPT, str(out)], env=env, capture_output=True, text=True, timeout=600)
    if "NotImplementedError: TODO(YOU)" in r.stderr:
        pytest.skip("TODO(YOU) pieces are not implemented yet")
    assert r.returncode == 0, r.stderr
    return np.load(out), r.stdout.strip()


def test_numba_and_pure_python_agree(tmp_path):
    y_py, flag_py = _run(tmp_path, True)
    y_nb, flag_nb = _run(tmp_path, False)
    assert flag_py == "False"
    assert np.max(np.abs(y_py - y_nb)) < 1e-5
