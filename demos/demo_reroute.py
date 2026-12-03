"""The same riff with the pedal order changing every bar -- listen for clicks.

Board: overdrive, phaser, chorus, delay.  Every bar the order is
rotated/reversed via a ("order", ...) event, which cross-fades the old and new
chains (equal power, 20 ms).  ``reroute_noxfade.wav`` repeats it with a 1-sample
cross-fade so you can hear what a hard switch would sound like.
Run:  python demos/demo_reroute.py
"""
from pathlib import Path

import numpy as np

from demo_ks_guitar import SR, riff, write_wav
from pedalboard2 import Board, render
from pedalboard2.pedals import Chorus, Delay, Overdrive, Phaser

OUT = Path(__file__).resolve().parent / "out"
BPM = 110.0


def make():
    return Board([Overdrive(name="od", drive=0.6, level_db=-4.0),
                  Phaser(name="phaser", sync="on", bpm=BPM, division="1/2", depth=0.8, feedback=0.5, mix=0.5),
                  Chorus(name="chorus", mix=0.4), Delay(name="delay", time_ms=300.0, feedback=0.4, mix=0.25)],
                 sr=SR, channels=1)


ORDERS = [["od", "phaser", "chorus", "delay"],
          ["phaser", "od", "chorus", "delay"],
          ["od", "chorus", "delay", "phaser"],
          ["delay", "chorus", "od", "phaser"]]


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
