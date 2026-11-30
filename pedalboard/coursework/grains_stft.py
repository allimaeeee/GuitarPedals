"""Assignment 7: grains, overlap-add and STFT (my own code, copied unchanged from
assigment7/ICMF26Assignment07.ipynb).

Feeds: pedals/pitch.py and pedals/tuner.py as reference (windowed frames, overlap-add, FFT analysis).
"""
from typing import Iterator

import numpy as np
import pyquist as pq


def hann_window(size: int) -> np.ndarray:
    """A periodic Hann window of the given size (provided for you)."""
    return 0.5 - 0.5 * np.cos(2 * np.pi * np.arange(size) / size)


def task1_extract_frames(source: pq.Audio, N: int, hop: int) -> Iterator[pq.Audio]:
    """Yield successive length-N frames of `source`, advancing by `hop` samples."""
    """Take a `source` audio, a frame length `N` (in samples), and a `hop` size (in samples).
        - **Yield** each frame as a `pq.Audio`.
        - Do **not** center or zero-pad. The first frame is samples `[0, N)`, the second is `[hop, N + hop)`, and so on.
        - **Drop any incomplete final frame** (only yield full frames of length `N`).
        - Preserve the channels of `source`."""
    samples = source.shape[0]
    for frame in range(0, samples - N + 1, hop):
        yield source[frame:frame + N]


def task2_extract_grains(source: pq.Audio, grain_length_ms: float, grain_hop_ms: float) -> np.ndarray:
    """Extract Hann-windowed grains as a [num_grains, num_samples, num_channels] float32 array."""
    '''`task2_extract_grains(source, grain_length_ms, grain_hop_ms)` should:
- Convert `grain_length_ms` and `grain_hop_ms` into sample counts using the source's sample rate.
- Call `list(task1_extract_frames(...))` to get the frames.
- Multiply each grain by a **Hann window** (use the provided `hann_window`) so grains taper smoothly to zero at both ends.
- Return an `np.ndarray` of dtype `float32` with shape `[num_grains, num_samples, num_channels]`.
Stacking the grains into one array (rather than a list of `pq.Audio`) is how frame-based processing is
usually represented in practice: you can index, slice, 
and transform the whole set with vectorized NumPy operations.'''
    sample_len = max(1, int(round(grain_length_ms * source.sample_rate / 1000.0)))
    sample_hop = max(1, int(round(grain_hop_ms * source.sample_rate / 1000.0)))
    frames = list(task1_extract_frames(source, sample_len, sample_hop))
    num_channels = np.asarray(source).reshape(len(source), -1).shape[1] #(num_channels, )
    if not frames:
        return np.zeros((0, sample_len, num_channels), dtype=np.float32) #fill empty
    grains = np.stack([np.asarray(f) for f in frames], axis=0)  # [num_grains, sample_len, num_channels]
    if grains.ndim == 2:  # defensive: 1-D (mono) frames
        grains = grains[..., None]
    window = np.asarray(hann_window(sample_len), dtype=np.float32) #(sample_len, )
    grains = grains * window[None, :, None] 
    grains = grains.astype(np.float32)
    return grains


def task3_assemble_grains(grains: np.ndarray, grain_hop_ms: float, sample_rate: int) -> pq.Audio:
    """Overlap-add `grains` spaced `grain_hop_ms` apart into one pq.Audio."""
    """- Take the `[num_grains, num_samples, num_channels]` array from Task 2; its shape gives you the grain count, grain length, and channel count.
    - Take a `sample_rate`, since a NumPy array carries none of its own. You need it to convert `grain_hop_ms` into samples and to build the returned `pq.Audio`.
    - Use `pq.Audio.zeros(...)` to create an empty buffer of *exactly* the length needed to hold all grains. Think about how you would compute this exact length! Use pen and paper if needed.
    - Overlap-add each grain into that buffer and return it.
    - Take the `[num_grains, num_samples, num_channels]` array from Task 2; its shape gives you the grain count, grain length, and channel count.
    - Take a `sample_rate`, since a NumPy array carries none of its own. You need it to convert `grain_hop_ms` into samples and to build the returned `pq.Audio`.
    - Use `pq.Audio.zeros(...)` to create an empty buffer of *exactly* the length needed to hold all grains. Think about how you would compute this exact length! Use pen and paper if needed.
    - Overlap-add each grain into that buffer and return it."""
    # grains = [num_grains, sample_len, num_channels]
    num_grains, sample_len, num_channels = grains.shape
    sample_hop = max(1, int(round(grain_hop_ms * sample_rate / 1000.0)))
    output_len = (num_grains - 1) * sample_hop + sample_len if num_grains > 0 else 0
    out = pq.Audio.zeros(output_len, num_channels, sample_rate)
    for i in range(num_grains):
        start = i * sample_hop
        out[start : start + sample_len] += grains[i]
    return out


def task5_stft(audio: pq.Audio, window_length: int, hop_length: int) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Return (magnitudes, phases) of the STFT of `audio`.
    - First convert the audio to mono by calling `audio.as_mono()`, and compute the STFT on that mono signal.
    - Precompute a Hann window with `hann_window(window_length)`.
    - Call `task1_extract_frames` on the mono audio to get frames of length `window_length` at `hop_length`.
    - Multiply each frame by the Hann window and take its real FFT (`np.fft.rfft`).
    - Split each spectrum into **magnitude** (`np.abs`) and **phase** (`np.angle`).
    - Return a tuple `(magnitudes, phases)`, where each is a list with one real-valued array per frame.
    Note that here we express window length and hop length in units of _samples_, not _milliseconds_ as in granular synthesis.
    """
    magnitudes = []
    phases = []
    mono = audio.as_mono()
    window = np.asarray(hann_window(window_length), dtype=np.float64) 
    for i in task1_extract_frames(mono, window_length, hop_length): #frames of len window_length at hop_length
        frame = np.asarray(i, dtype=np.float64).reshape(-1)  
        hannframe = frame * window
        spectrum = np.fft.rfft(hannframe)                   
        magnitudes.append(np.abs(spectrum))
        phases.append(np.angle(spectrum))
    return magnitudes, phases


def task6_istft(magnitudes: list[np.ndarray], phases: list[np.ndarray], hop_length: int, sample_rate: int) -> pq.Audio:
    """Reconstruct audio from STFT `magnitudes` and `phases` by overlap-add.
    First recombine each frame's magnitude and phase back into a single complex spectrum
    a complex number given in **polar** form (a magnitude and a phase angle) converts to **Cartesian** form
    take the inverse real FFT (`np.fft.irfft`) of each recombined frame and overlap-add the frames at `hop_length`
    the magnitude and phase lists carry no sample rate, so `task6_istft(magnitudes, phases, hop_length, sample_rate)`
    takes one to attach to the `pq.Audio` it returns"""
    num_frames = len(magnitudes)
    if num_frames == 0:
        return pq.Audio(np.zeros(0, dtype=np.float32), sample_rate=sample_rate)
    frame_len = len(magnitudes[0])
    N = 2 * (frame_len - 1)
    out = np.zeros((num_frames - 1) * hop_length + N, dtype=np.float64)
    for i, (magnitude, phase) in enumerate(zip(magnitudes, phases)):
        spectrum = magnitude * (np.cos(phase) + 1j * np.sin(phase)) 
        frame = np.fft.irfft(spectrum, n=N)                    
        start = i * hop_length
        out[start : start + N] += frame
    audio = pq.Audio(out.astype(np.float32), sample_rate=sample_rate)
    return audio
