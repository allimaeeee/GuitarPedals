"""Regenerates pedalboard2/presets/*.json from the definitions below."""
from pathlib import Path

from pedalboard2 import Board
from pedalboard2.pedals import Amp, Chorus, Delay, Fuzz, Overdrive, Phaser, Reverb, Univibe

OUT = Path(__file__).resolve().parent.parent / "pedalboard2" / "presets"

PRESETS = {
    "clean": [
        Amp(name="amp", cab="2x12", gain=0.15, bass=0.55, mid=0.5, treble=0.55, presence=0.4, sag=0.2, master_db=-4.0),
        Chorus(name="chorus", rate=0.6, depth_ms=2.5, mix=0.25),
        Reverb(name="reverb", mix=0.15, decay_s=1.4, damping=0.5),
    ],
    "crunch": [
        Overdrive(name="od", drive=0.45, tone=0.55, level_db=-3.0),
        Amp(name="amp", cab="4x12", gain=0.45, bass=0.5, mid=0.6, treble=0.55, presence=0.5, sag=0.4, master_db=-6.0),
        Delay(name="delay", time_ms=330.0, feedback=0.3, mix=0.15, lp_hz=3500.0),
        Reverb(name="reverb", mix=0.12, decay_s=1.2, damping=0.6),
    ],
    "swirl": [
        Amp(name="amp", cab="1x12", gain=0.2, bass=0.45, mid=0.55, treble=0.6, presence=0.5, sag=0.1, master_db=-4.0),
        Univibe(name="univibe", rate=0.9, intensity=0.85),
        Phaser(name="phaser", rate=0.3, depth=0.7, feedback=0.4, stages="4", mix=0.35),
        Reverb(name="reverb", mix=0.15, decay_s=1.6, damping=0.5),
    ],
    "fuzz_lead": [
        Fuzz(name="fuzz", fuzz=0.8, bias=0.1, gate=0.15, tone=0.55, level_db=-8.0),
        Amp(name="amp", cab="4x12", gain=0.55, bass=0.5, mid=0.65, treble=0.5, presence=0.45, sag=0.5, master_db=-8.0),
        Delay(name="delay", sync="on", bpm=110.0, division="1/8d", feedback=0.45, mix=0.28, lp_hz=3000.0),
        Reverb(name="reverb", mix=0.2, decay_s=2.5, damping=0.55),
    ],
    "ambient": [
        Amp(name="amp", cab="2x12", gain=0.1, bass=0.5, mid=0.45, treble=0.5, presence=0.3, sag=0.1, master_db=-4.0),
        Chorus(name="chorus", rate=0.35, depth_ms=5.0, mix=0.5, spread=1.0),
        Delay(name="delay", pingpong="on", sync="on", bpm=110.0, division="1/4d", feedback=0.6, mix=0.4, lp_hz=2500.0),
        Reverb(name="reverb", mix=0.5, decay_s=6.0, damping=0.65, predelay_ms=30.0),
    ],
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, pedals in PRESETS.items():
        Board(pedals, sr=44100, channels=1).save(OUT / f"{name}.json")
        print("wrote", OUT / f"{name}.json")
