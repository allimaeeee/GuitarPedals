"""Regenerates pedalboard2/presets/*.json from the definitions below."""
from pathlib import Path

from pedalboard2 import Board
from pedalboard2.pedals import (Amp, Cab, Chorus, Compressor, Delay, EQ, Fuzz, NoiseGate, Overdrive,
                                Reverb, Wah)

OUT = Path(__file__).resolve().parent.parent / "pedalboard2" / "presets"

PRESETS = {
    "clean": [
        NoiseGate(name="gate", threshold_db=-62.0),
        Compressor(name="comp", threshold_db=-24.0, ratio=3.0, attack_ms=15.0, release_ms=150.0, makeup_db=3.0),
        Amp(name="amp", cab="off", gain=0.15, bass=0.55, mid=0.5, treble=0.55, presence=0.4, sag=0.2, master_db=-4.0),
        Cab(name="cab", voicing="2x12"),
        EQ(name="eq", hs_freq=7000.0, hs_gain=-2.0, b2_freq=2500.0, b2_gain=1.5),
        Chorus(name="chorus", rate=0.6, depth_ms=2.5, mix=0.25),
        Reverb(name="reverb", mix=0.15, decay_s=1.4, damping=0.5),
    ],
    "crunch": [
        NoiseGate(name="gate", threshold_db=-58.0),
        Compressor(name="comp", threshold_db=-20.0, ratio=2.5, makeup_db=2.0),
        Overdrive(name="od", drive=0.45, tone=0.55, level_db=-3.0),
        Amp(name="amp", cab="off", gain=0.45, bass=0.5, mid=0.6, treble=0.55, presence=0.5, sag=0.4, master_db=-6.0),
        Cab(name="cab", voicing="4x12"),
        Delay(name="delay", time_ms=330.0, feedback=0.3, mix=0.15, lp_hz=3500.0),
        Reverb(name="reverb", mix=0.12, decay_s=1.2, damping=0.6),
    ],
    "funk_wah": [
        Compressor(name="comp", threshold_db=-26.0, ratio=5.0, attack_ms=3.0, release_ms=80.0, makeup_db=5.0),
        Wah(name="wah", mode="envelope", freq_min=350.0, freq_max=2400.0, q=5.0, sens=7.0,
            env_attack_ms=3.0, env_release_ms=110.0),
        Amp(name="amp", cab="off", gain=0.2, bass=0.45, mid=0.55, treble=0.6, presence=0.5, sag=0.1, master_db=-4.0),
        Cab(name="cab", voicing="1x12"),
        Chorus(name="chorus", rate=0.9, depth_ms=2.0, mix=0.2),
    ],
    "fuzz_lead": [
        NoiseGate(name="gate", threshold_db=-55.0, hold_ms=80.0),
        Fuzz(name="fuzz", fuzz=0.8, bias=0.1, gate=0.15, tone=0.55, level_db=-8.0),
        Amp(name="amp", cab="off", gain=0.55, bass=0.5, mid=0.65, treble=0.5, presence=0.45, sag=0.5, master_db=-8.0),
        Cab(name="cab", voicing="4x12"),
        Delay(name="delay", sync="on", bpm=110.0, division="1/8d", feedback=0.45, mix=0.28, lp_hz=3000.0),
        Reverb(name="reverb", mix=0.2, decay_s=2.5, damping=0.55),
    ],
    "ambient": [
        Compressor(name="comp", threshold_db=-28.0, ratio=3.0, attack_ms=20.0, release_ms=300.0, makeup_db=4.0),
        Chorus(name="chorus", rate=0.35, depth_ms=5.0, mix=0.5, spread=1.0),
        Amp(name="amp", cab="off", gain=0.1, bass=0.5, mid=0.45, treble=0.5, presence=0.3, sag=0.1, master_db=-4.0),
        Cab(name="cab", voicing="2x12"),
        Delay(name="delay", pingpong="on", sync="on", bpm=110.0, division="1/4d", feedback=0.6, mix=0.4, lp_hz=2500.0),
        Reverb(name="reverb", mix=0.5, decay_s=6.0, damping=0.65, predelay_ms=30.0),
        EQ(name="eq", hs_freq=6000.0, hs_gain=-4.0, ls_freq=150.0, ls_gain=-3.0),
    ],
}

if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    for name, pedals in PRESETS.items():
        Board(pedals, sr=44100, channels=1).save(OUT / f"{name}.json")
        print("wrote", OUT / f"{name}.json")
