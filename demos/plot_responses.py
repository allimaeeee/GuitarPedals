"""Frequency responses of the amp's cabinet voicings and tone controls.

Cabinet: the impulse response synthesised from an EQ curve (dsp/ir_synth.py), FFT'd directly.
Tone stack: a very quiet impulse through the Amp with the cabinet off (quiet enough that the preamp's
tanh is in its linear region), so the FFT of the output is the stack's response.
Saves demos/out/responses.png; pass --show to open the window.
"""
import sys
from pathlib import Path

import matplotlib

if "--show" not in sys.argv:
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from pedalboard2.dsp.ir_synth import CAB_VOICINGS, cab_ir
from pedalboard2.pedals import Amp

SR = 44100
OUT = Path(__file__).resolve().parent / "out"


def amp_response(n=16384, eps=1e-4, **kw):
    amp = Amp(name="p", cab="off", gain=0.0, master_db=0.0, sag=0.0, **kw)
    amp.prepare(SR, 1024, 1)
    x = np.zeros((1, n)); x[0, 0] = eps
    y = np.concatenate([np.array(amp.process(x[:, s:s + 1024])) for s in range(0, n, 1024)], axis=1)[0]
    H = np.fft.rfft(y) / eps
    return np.fft.rfftfreq(n, 1 / SR)[1:], 20 * np.log10(np.abs(H[1:]) + 1e-9)


def main():
    fig, ax = plt.subplots(1, 2, figsize=(13, 5))
    a = ax[0]
    for v in CAB_VOICINGS:
        h = cab_ir(SR, v, 2048, 0.0)
        H = np.fft.rfft(h, 16384)
        a.semilogx(np.fft.rfftfreq(16384, 1 / SR)[1:], 20 * np.log10(np.abs(H[1:]) + 1e-9), label=v)
    h = cab_ir(SR, "4x12", 2048, 0.8)
    H = np.fft.rfft(h, 16384)
    a.semilogx(np.fft.rfftfreq(16384, 1 / SR)[1:], 20 * np.log10(np.abs(H[1:]) + 1e-9), "--", label="4x12 bright +0.8")
    a.set_title("Amp cabinet (IR from EQ curve)"); a.set_ylim(-60, 15)
    a = ax[1]
    for label, kw in [("flat (0.5)", {}), ("bass 1.0", dict(bass=1.0)), ("bass 0.0", dict(bass=0.0)),
                      ("mid 1.0", dict(mid=1.0)), ("treble 1.0", dict(treble=1.0)), ("treble 0.0", dict(treble=0.0)),
                      ("presence 1.0", dict(presence=1.0))]:
        f, d = amp_response(**kw); a.semilogx(f, d, label=label)
    a.set_title("Amp tone stack + presence (cabinet off)"); a.set_ylim(-40, 25)
    for a in ax:
        a.set_xlim(20, 20000); a.grid(True, which="both", alpha=0.3); a.set_xlabel("Hz"); a.set_ylabel("dB"); a.legend(fontsize=8)
    fig.tight_layout()
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "responses.png", dpi=110)
    print("wrote", OUT / "responses.png")
    if "--show" in sys.argv:
        plt.show()


if __name__ == "__main__":
    main()
