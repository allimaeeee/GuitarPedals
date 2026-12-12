"""Offline rendering with sample-accurate automation, and the Pyquist bridge.

``render`` pushes a whole signal through a Board in blocks, splitting blocks
at each event so that a parameter / order / bypass change takes effect on the
exact sample.  Because every pedal is block-size invariant, the result is
identical to any other block partition (see tests).

Pyquist's ``pq.Audio.samples`` is float32 shaped ``(num_samples, channels)``;
the pedals use float64 ``(channels, n)``.  The bridge transposes and converts.
"""
import numpy as np


# Convert input to the internal layout (channels, samples) float64; Pyquist stores (samples, channels) float32.
def audio_to_array(audio):
    """pq.Audio | ndarray -> (channels, n) float64.  1-D arrays are mono;
    2-D ndarrays are taken as already (channels, n)."""
    if hasattr(audio, "samples") and hasattr(audio, "sample_rate"):
        return np.ascontiguousarray(audio.samples.T, dtype=np.float64)
    a = np.asarray(audio, dtype=np.float64)
    return a[None, :] if a.ndim == 1 else a


# Convert back to a Pyquist Audio object (import is local so pyquist is only needed when used).
def array_to_audio(arr, sr):
    """(channels, n) array -> pq.Audio (float32, (n, channels))."""
    import pyquist as pq
    return pq.Audio(np.ascontiguousarray(np.asarray(arr).T, dtype=np.float32), int(sr))


# Offline renderer: feeds audio through the board in blocks, firing automation events at exact samples.
def render(board, audio_in, sr, events=(), block=512, tail_sec=0.0):
    """Render ``audio_in`` through ``board`` -> float32 (channels_out, n).

    events: list of (time_sec, action), action being one of
      ("param", pedal, param, value) | ("order", [names]) | ("state", dict)
      | ("bypass", name, bool)
    """
    # Optionally append silence so reverb/delay tails are not cut off.
    x = audio_to_array(audio_in)
    if tail_sec > 0:
        x = np.concatenate([x, np.zeros((x.shape[0], int(round(tail_sec * sr))))], axis=1)
    C, N = x.shape
    board.prepare(sr, block, C)
    # Convert event times from seconds to sample indices and sort them.
    evs = sorted(((int(round(t * sr)), a) for t, a in events), key=lambda e: e[0])
    # Output is float32 (the file/Pyquist format) with the board's output channel count.
    out = np.zeros((board.out_channels, N), dtype=np.float32)
    pos, ei = 0, 0
    # Apply all events due at or before the current sample...
    while pos < N:
        while ei < len(evs) and evs[ei][0] <= pos:
            board.apply_event(evs[ei][1])
            ei += 1
        # ...then shorten this block so it ends exactly where the next event is due.
        stop = min(N, pos + block)
        if ei < len(evs):
            stop = min(stop, max(evs[ei][0], pos + 1))
        y = board.process(x[:, pos:stop])
        out[:, pos:stop] = y
        pos = stop
    return out


# Convenience wrapper: Pyquist Audio in, Pyquist Audio out.
def process_pq(board, pq_audio, events=None, block=512, tail_sec=0.0):
    """Run a ``pq.Audio`` through the board and return a ``pq.Audio``."""
    sr = pq_audio.sample_rate
    if sr is None:
        raise ValueError("pq.Audio needs a sample_rate")
    y = render(board, pq_audio, sr, events or [], block=block, tail_sec=tail_sec)
    return array_to_audio(y, sr)
