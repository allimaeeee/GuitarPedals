"""Frequency responses of EQ, filter, wah and cab sim (measured through process()).

Each pedal is fed a unit impulse and the FFT of its output is the magnitude
response (valid because each pedal is linear and time-invariant at fixed
settings).  Saves demos/out/responses.png; pass --show to open the window.
"""
import sys
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pedalboard2.pedals import Cab, EQ, Filter, Wah

SR = 44100
OUT = Path(__file__).resolve().parent / "out"


def response(pedal, n=16384):
    pedal.prepare(SR, 1024, 1)
    x = np.zeros((1, n)); x[0, 0] = 1.0
    y = np.concatenate([np.array(pedal.process(x[:, s:s + 1024])) for s in range(0, n, 1024)], axis=1)[0]
    H = np.fft.rfft(y)
    return np.fft.rfftfreq(n, 1 / SR)[1:], 20 * np.log10(np.abs(H[1:]) + 1e-9)


def main():
    fig, ax = plt.subplots(2, 2, figsize=(13, 9))
    a = ax[0, 0]
    for label, kw in [("flat", {}), ("+6 dB @ 1k", dict(b2_gain=6.0)), ("-9 dB @ 300 Hz Q2", dict(b1_gain=-9.0, b1_q=2.0)),
                      ("shelves +6/-6", dict(ls_gain=6.0, hs_gain=-6.0)), ("mid scoop + hi boost", dict(b2_gain=-8.0, b2_q=0.7, b3_gain=5.0, hs_gain=3.0))]:
        f, d = response(EQ(name="p", **kw)); a.semilogx(f, d, label=label)
    a.set_title("EQ (5-band RBJ)"); a.set_ylim(-15, 15)
    a = ax[0, 1]
    for mode in ("lowpass", "bandpass", "highpass", "notch"):
        f, d = response(Filter(name="p", mode=mode, cutoff=1000.0, resonance=4.0)); a.semilogx(f, d, label=f"{mode} Q=4")
    f, d = response(Filter(name="p", mode="lowpass", cutoff=1000.0, resonance=0.707)); a.semilogx(f, d, "--", label="lowpass Q=0.707")
    f, d = response(Filter(name="p", mode="lowpass", cutoff=1000.0, resonance=15.0)); a.semilogx(f, d, ":", label="lowpass Q=15")
    a.set_title("State-variable filter, fc = 1 kHz"); a.set_ylim(-60, 30)
    a = ax[1, 0]
    for pos in (0.0, 0.25, 0.5, 0.75, 1.0):
        f, d = response(Wah(name="p", pedal=pos, q=5.0)); a.semilogx(f, d, label=f"pedal={pos}")
    a.set_title("Wah (manual), 350 Hz - 2.2 kHz, Q=5"); a.set_ylim(-50, 10)
    a = ax[1, 1]
    for v in ("4x12", "2x12", "1x12", "direct"):
        f, d = response(Cab(name="p", voicing=v)); a.semilogx(f, d, label=v)
    f, d = response(Cab(name="p", voicing="4x12", brightness=0.8)); a.semilogx(f, d, "--", label="4x12 bright +0.8")
    a.set_title("Cabinet sim (IR from EQ curve)"); a.set_ylim(-60, 15)
    for a in ax.flat:
        a.set_xlim(20, 20000); a.grid(True, which="both", alpha=0.3); a.set_xlabel("Hz"); a.set_ylabel("dB"); a.legend(fontsize=8)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "responses.png", dpi=110)
    print("wrote", OUT / "responses.png")
    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
