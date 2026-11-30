"""Tier 2/3 demos: phaser, tremolo, univibe, pitch shifter/octaver, tuner, looper, DI re-amp.

Run:  PYTHONPATH=.:demos python demos/demo_tier2_3.py   -> demos/out/t2_*.wav, t3_*.wav
"""
from pathlib import Path

import numpy as np

from demo_ks_guitar import SR, ks_note, midi_hz, riff, write_wav
from pedalboard2 import Board, render
from pedalboard2.pedals import (Amp, Cab, DIBox, Delay, Fuzz, Looper, Octaver, Overdrive, Phaser, PitchShifter,
                                Reverb, Tremolo, Tuner, Univibe)

OUT = Path(__file__).resolve().parent / "out"
BPM = 110.0


def save(name, y, peak=0.7):
    y = np.atleast_2d(y)
    y = y * (peak / np.abs(y).max()) if np.abs(y).max() > peak else y
    write_wav(OUT / name, y)
    print(f"wrote {name:18s} {y.shape[0]}ch {y.shape[1] / SR:5.1f}s peak {np.abs(y).max():.2f}")


def amp_chain(*extra):
    return [Amp(name="amp", gain=0.25, master_db=-4.0), Cab(name="cab", voicing="2x12"), *extra]


if __name__ == "__main__":
    OUT.mkdir(exist_ok=True)
    x = riff(SR, BPM, bars=4)

    def go(name, pedals, tail=2.0, ev=()):
        save(name, render(Board(pedals, sr=SR, channels=1), x, SR, list(ev), block=512, tail_sec=tail))

    go("t2_phaser.wav", amp_chain(Phaser(name="ph", rate=0.4, depth=0.9, feedback=0.6, stages="6", mix=0.6)))
    go("t2_tremolo_sine.wav", amp_chain(Tremolo(name="tr", sync="on", bpm=BPM, division="1/8", depth=0.7)))
    go("t2_tremolo_square.wav", amp_chain(Tremolo(name="tr", shape="square", sync="on", bpm=BPM, division="1/16", depth=1.0)))
    go("t2_univibe.wav", [Overdrive(name="od", drive=0.35, level_db=-4.0), Univibe(name="uv", rate=0.8, intensity=0.9), *amp_chain()[:0]]
       + amp_chain())
    go("t2_octaver.wav", [Octaver(name="oct", down=0.8, up=0.0, dry=0.6)] + amp_chain())
    go("t2_pitch_fifth_up.wav", [PitchShifter(name="ps", semitones=7.0, mix=0.5, window_ms=60.0)] + amp_chain())
    # automated: glide a whammy-style shift down an octave and back
    go("t2_pitch_whammy.wav", [PitchShifter(name="ps", semitones=0.0, mix=1.0, window_ms=50.0)] + amp_chain(),
       ev=[(4.0, ("param", "ps", "semitones", -12.0)), (6.0, ("param", "ps", "semitones", 0.0))])

    # tuner: pluck each open string, print what it hears
    print("\ntuner (KS strings, pluck detuned by +/- cents):")
    for name, midi, detune in [("E2", 40, 0), ("A2", 45, -14), ("D3", 50, 9), ("G3", 55, 0), ("B3", 59, 23), ("E4", 64, -31)]:
        f = midi_hz(midi) * 2 ** (detune / 1200)
        t = Tuner(name="tu")
        render(Board([t], sr=SR, channels=1), ks_note(f, 1.5, SR)[:int(0.5 * SR)], SR, block=256)   # while it rings
        print(f"  played {name} {detune:+4d} cents  ->  {t.note:3s} {t.cents:+6.1f} cents ({t.frequency:7.2f} Hz, conf {t.confidence:.2f})")

    # looper: 1 bar quantised to a bar; play it; overdub a lead line on top; then play both
    bar = 4 * 60.0 / BPM
    one_bar = riff(SR, BPM, bars=1)[:int(bar * SR)]
    lead = np.zeros(int(8 * bar * SR))
    for k, m in enumerate([64, 67, 71, 69, 67, 64, 62, 64]):
        n = ks_note(midi_hz(m + 12), 1.2, SR, seed=k)
        s = int((2 * bar + k * bar / 4) * SR)
        lead[s:s + len(n)] += 0.3 * n[:len(lead) - s]
    inp = np.zeros_like(lead); inp[:len(one_bar)] = one_bar; inp += lead
    lp = Looper(name="lp", quantize="bar", bpm=BPM, level=0.9, feedback=0.85)
    ev = [(0.02, ("param", "lp", "state", "record")), (0.5 * bar, ("param", "lp", "state", "play")),
          (2 * bar, ("param", "lp", "state", "overdub")), (4 * bar, ("param", "lp", "state", "play"))]
    save("t3_looper.wav", render(Board([lp, *amp_chain(), Reverb(name="rv", mix=0.15)], sr=SR, channels=1), inp, SR, ev, block=512, tail_sec=2.0))
    print(f"  looper length = {lp.length} samples = {lp.length / SR / bar:.3f} bars")

    # DI box + re-amp: capture the dry guitar, process live through one preset, re-amp the DI through another
    from demo_ks_guitar import PRESETS
    live = Board.load(PRESETS / "crunch.json", sr=SR, channels=1)
    live.pedals.insert(0, DIBox(name="di"))
    live.prepare(SR, 512, 1)
    wet, taps = render(live, x, SR, block=512, tail_sec=2.0, return_taps=True)
    save("t3_di_live_crunch.wav", wet)
    save("t3_di_dry.wav", taps["di"], peak=0.9)
    reamp = Board.load(PRESETS / "fuzz_lead.json", sr=SR, channels=1)
    save("t3_di_reamped_fuzz.wav", render(reamp, taps["di"][0], SR, block=512, tail_sec=2.0))
