"""Tempo-sync helpers: note divisions measured in beats (quarter notes)."""
# Length of each note division in beats (quarter notes); 'd' = dotted (x1.5), 't' = triplet (x2/3).
BEATS = {"1/1": 4.0, "1/2": 2.0, "1/4": 1.0, "1/8": 0.5, "1/16": 0.25,
         "1/4d": 1.5, "1/8d": 0.75, "1/4t": 2.0 / 3.0, "1/8t": 1.0 / 3.0}
DIVISIONS = list(BEATS)


def division_ms(bpm, div):
    """Duration of one ``div`` note in milliseconds (bpm may be an array)."""
    return 60000.0 / bpm * BEATS[div]


def division_hz(bpm, div):
    """LFO rate (cycles/s) that completes one cycle per ``div`` note."""
    return bpm / 60.0 / BEATS[div]
