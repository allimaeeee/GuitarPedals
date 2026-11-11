"""[AI] Same callback for live and file modes, so tests are reproducible.

Live:    run_live(board)           -> sounddevice duplex stream
Offline: render_file(board, in, out, block=128)
"""
import time
import numpy as np


def render_array(board, x, block=128):
    out = np.empty_like(x)
    for i in range(0, len(x), block):
        out[i:i + block] = board.process(x[i:i + block])
    return out


def render_file(board, in_path, out_path, block=128):
    import soundfile as sf
    x, sr = sf.read(in_path, dtype="float64")
    if x.ndim > 1:
        x = x[:, 0]
    sf.write(out_path, render_array(board, x, block), sr)


class Stats:
    def __init__(self):
        self.underruns = 0
        self.max_ms = 0.0
        self.sum_ms = 0.0
        self.blocks = 0


def run_live(board, sr=48000, block=128, device=None, tap=None, seconds=None):
    """tap: optional list; dry/wet blocks appended for the DI/record tap."""
    import sounddevice as sd
    stats = Stats()

    def cb(indata, outdata, frames, time_info, status):
        t0 = time.perf_counter()
        if status:
            stats.underruns += 1  # TODO(YOU): log status flags separately
        dry = indata[:, 0].astype(np.float64)
        wet = board.process(dry)
        outdata[:, :] = wet[:, None].astype(np.float32)
        if tap is not None:
            tap.append((dry.copy(), wet.copy()))
        ms = (time.perf_counter() - t0) * 1e3
        stats.max_ms = max(stats.max_ms, ms)
        stats.sum_ms += ms
        stats.blocks += 1

    with sd.Stream(samplerate=sr, blocksize=block, device=device,
                   channels=(1, 2), dtype="float32", callback=cb, latency="low"):
        if seconds:
            time.sleep(seconds)
        else:
            input("Running. Enter to stop.\n")
    budget = block / sr * 1e3
    print(f"blocks={stats.blocks} avg={stats.sum_ms/max(stats.blocks,1):.3f}ms "
          f"max={stats.max_ms:.3f}ms budget={budget:.2f}ms underruns={stats.underruns}")
    return stats
