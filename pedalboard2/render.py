"""Offline rendering with sample-accurate automation, and the Pyquist bridge.

``render`` pushes a whole signal through a Board in blocks, splitting blocks
at each event so that a parameter / order / bypass change takes effect on the
exact sample.  Because every pedal is block-size invariant, the result is
identical to any other block partition (see tests).

Pyquist's ``pq.Audio.samples`` is float32 shaped ``(num_samples, channels)``;
the pedals use float64 ``(channels, n)``.  The bridge transposes and converts.
"""
import numpy as np


def audio_to_array(audio):
    """pq.Audio | ndarray -> (channels, n) float64.  1-D arrays are mono;
    2-D ndarrays are taken as already (channels, n)."""
    if hasattr(audio, "samples") and hasattr(audio, "sample_rate"):
        return np.ascontiguousarray(audio.samples.T, dtype=np.float64)
    a = np.asarray(audio, dtype=np.float64)
    return a[None, :] if a.ndim == 1 else a


def array_to_audio(arr, sr):
    """(channels, n) array -> pq.Audio (float32, (n, channels))."""
    import pyquist as pq
    return pq.Audio(np.ascontiguousarray(np.asarray(arr).T, dtype=np.float32), int(sr))


def render(board, audio_in, sr, events=(), block=512, tail_sec=0.0, return_taps=False):
    """Render ``audio_in`` through ``board`` -> float32 (channels_out, n).

    events: list of (time_sec, action), action being one of
      ("param", pedal, param, value) | ("order", [names]) | ("state", dict)
      | ("bypass", name, bool)

    With ``return_taps=True`` returns ``(out, {di_box_name: float32 (channels, n)})``
    -- the recordings of every DIBox on the board (the second output).
    """
    x = audio_to_array(audio_in)
    if tail_sec > 0:
        x = np.concatenate([x, np.zeros((x.shape[0], int(round(tail_sec * sr))))], axis=1)
    C, N = x.shape
    board.prepare(sr, block, C)
    if return_taps:
        for d in board.di_boxes():
            d.start_recording()
    evs = sorted(((int(round(t * sr)), a) for t, a in events), key=lambda e: e[0])
    out = np.zeros((board.out_channels, N), dtype=np.float32)
    pos, ei = 0, 0
    while pos < N:
        while ei < len(evs) and evs[ei][0] <= pos:
            board.apply_event(evs[ei][1])
            ei += 1
        stop = min(N, pos + block)
        if ei < len(evs):
            stop = min(stop, max(evs[ei][0], pos + 1))
        y = board.process(x[:, pos:stop])
        out[:, pos:stop] = y
        pos = stop
    if return_taps:
        return out, {d.name: d.recording() for d in board.di_boxes()}
    return out


def process_pq(board, pq_audio, events=None, block=512, tail_sec=0.0):
    """Run a ``pq.Audio`` through the board and return a ``pq.Audio``."""
    sr = pq_audio.sample_rate
    if sr is None:
        raise ValueError("pq.Audio needs a sample_rate")
    y = render(board, pq_audio, sr, events or [], block=block, tail_sec=tail_sec)
    return array_to_audio(y, sr)
