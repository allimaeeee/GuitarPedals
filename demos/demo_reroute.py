"""The same riff with the pedal order changing every bar -- listen for clicks.

Board: comp, overdrive, wah(lfo), chorus, delay.  Every bar the order is
rotated/reversed via a ("order", ...) event, which cross-fades the old and new
chains (equal power, 20 ms).  ``reroute_noxfade.wav`` repeats it with a 1-sample
cross-fade so you can hear what a hard switch would sound like.
Run:  python demos/demo_reroute.py
"""
from pathlib import Path

import numpy as np

from demo_ks_guitar import SR, riff, write_wav
from pedalboard2 import Board, render
from pedalboard2.pedals import Chorus, Compressor, Delay, Overdrive, Wah

OUT = Path(__file__).resolve().parent / "out"
BPM = 110.0


def make():
    return Board([Compressor(name="comp", makeup_db=3.0), Overdrive(name="od", drive=0.6, level_db=-4.0),
                  Wah(name="wah", mode="lfo", sync="on", bpm=BPM, division="1/4", pedal=0.55, depth=0.8, q=4.0),
                  Chorus(name="chorus", mix=0.4), Delay(name="delay", time_ms=300.0, feedback=0.4, mix=0.25)],
                 sr=SR, channels=1)


ORDERS = [["comp", "od", "wah", "chorus", "delay"],
          ["wah", "od", "comp", "chorus", "delay"],
          ["od", "wah", "chorus", "delay", "comp"],
          ["delay", "chorus", "od", "wah", "comp"]]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    x = riff(SR, BPM, bars=8)
    bar = 4 * 60.0 / BPM
    for xf, tag in ((20.0, "reroute"), (0.02, "reroute_noxfade")):
        ev = [(k * bar, ("order", ORDERS[k % len(ORDERS)], xf)) for k in range(1, 8)]
        y = render(make(), x, SR, ev, block=512, tail_sec=2.0)
        y = y * (0.7 / max(np.abs(y).max(), 0.7))
        write_wav(OUT / f"{tag}.wav", y)
        print(f"wrote {tag}.wav  max |step| = {np.abs(np.diff(y, axis=1)).max():.3f}")
