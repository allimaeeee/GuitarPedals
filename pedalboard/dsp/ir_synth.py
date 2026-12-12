"""Impulse responses synthesised in code (no IR files).

Reverb IR
    Decaying stereo noise.  Real rooms lose high frequencies faster than low
    ones, so the noise is split into three bands (low / mid / high, with smooth
    FFT-domain crossovers); each band gets its own exponential envelope with an
    RT60 set by ``decay`` and ``damping``; the bands are summed, a few sparse
    early reflections are added, and the result is delayed by ``predelay``.
    Left and right use independent noise so the wet signal is decorrelated
    (width).  The IR is energy-normalised.

Cab IR
    A speaker cabinet is mostly a fixed EQ: a low-end resonance, a presence
    bump and a steep roll-off near 5 kHz.  A log-frequency magnitude curve is
    drawn from a few breakpoints, converted to a *minimum-phase* impulse
    response with the homomorphic (cepstral) method, and windowed to the
    requested length.
"""
import numpy as np

# (freq Hz, gain dB) breakpoints
# Speaker cabinet EQ curves as (frequency Hz, gain dB) breakpoints; 'direct' is flat (no cabinet colouration).
CAB_VOICINGS = {
    "4x12":   [(20, -60), (60, -24), (90, -3), (110, 4), (180, 0), (400, -4), (800, -2),
               (1800, 2), (2800, 6), (4000, 2), (5200, -14), (7000, -34), (12000, -60), (22050, -70)],
    "2x12":   [(20, -60), (70, -22), (110, 2), (200, 1), (500, -1), (1200, 3), (2500, 5),
               (3500, 2), (5500, -12), (8000, -32), (12000, -55), (22050, -70)],
    "1x12":   [(20, -60), (90, -24), (140, 1), (250, 3), (600, 1), (1500, 2), (2200, 4),
               (3200, -2), (4800, -14), (7000, -32), (12000, -55), (22050, -70)],
    "direct": [(20, 0), (22050, 0)],
}


# Smooth (sigmoid on log-frequency) low / mid / high crossovers that sum to 1, used to give each band its own decay time.
def _smooth_band_masks(L, sr, f_lo=400.0, f_hi=4000.0):
    f = np.fft.rfftfreq(L, 1 / sr)
    lf = np.log2(np.maximum(f, 1.0))
    lo = 1 / (1 + np.exp((lf - np.log2(f_lo)) * 6))
    hi = 1 / (1 + np.exp(-(lf - np.log2(f_hi)) * 6))
    return lo, 1 - lo - hi, hi


# Synthesise a reverb impulse response from filtered, exponentially decaying noise.
def reverb_ir(sr, decay=2.0, damping=0.5, predelay_ms=10.0, channels=2, seed=1):
    """Stereo reverb IR, shape (channels, L); RT60 of the mid band is ``decay`` s."""
    # Seeded noise: the same settings always give the same reverb.
    rng = np.random.default_rng(seed)
    pre = int(round(predelay_ms * 1e-3 * sr))
    Lbody = int(decay * 1.4 * sr)
    L = pre + Lbody
    t = np.arange(Lbody) / sr
    # Decay time per band: damping makes highs die faster and lows slightly slower than the mid RT60.
    rts = (decay * (1 + 0.3 * damping), decay, max(decay * (1 - 0.85 * damping), 0.05))
    masks = _smooth_band_masks(Lbody, sr)
    ir = np.zeros((channels, L))
    for c in range(channels):
        # Independent noise per channel decorrelates left/right (stereo width).
        noise = rng.standard_normal(Lbody)
        N = np.fft.rfft(noise)
        body = np.zeros(Lbody)
        for m, rt in zip(masks, rts):
            band = np.fft.irfft(N * m, Lbody)
            # exp(-6.9 t / RT60) falls by 60 dB (a factor 1000) at t = RT60.
            body += band * np.exp(-6.907755 * t / rt)
        # Short fade-in avoids a click at the start of the tail.
        body *= np.minimum(t / 0.004, 1.0)            # 4 ms fade-in: no click onset
        # sparse early reflections
        # A few sparse early reflections give the sense of room walls.
        for _ in range(10):
            k = int(rng.uniform(0.004, 0.045) * sr)
            body[k] += rng.choice([-1, 1]) * rng.uniform(0.4, 1.2) * 4 * np.exp(-6.9 * k / sr / rts[1] * 1.0)
        ir[c, pre:] = body
    # trim where the tail is below -70 dB of the peak envelope
    # Smoothed energy envelope, used to cut off the tail once it is 70 dB below the peak.
    env = np.sqrt(np.convolve(np.mean(ir ** 2, axis=0), np.ones(512) / 512, "same"))
    keep = np.nonzero(env > env.max() * 10 ** (-70 / 20))[0]
    ir = ir[:, : max(keep[-1] + 1, pre + 256)]
    # Normalise energy so changing decay does not change loudness.
    ir /= np.sqrt(np.sum(ir ** 2, axis=1, keepdims=True))
    return ir


# Homomorphic method: log magnitude -> cepstrum -> fold onto positive time -> exponentiate. Gives the minimum-phase impulse response with the requested magnitude.
def min_phase_from_magnitude(mag, nfft):
    """Homomorphic min-phase IR (length nfft) from an rfft-grid magnitude."""
    logmag = np.log(np.maximum(mag, 1e-9))
    cep = np.fft.irfft(logmag, nfft)
    fold = np.zeros(nfft)
    fold[0] = cep[0]
    fold[1:nfft // 2] = 2 * cep[1:nfft // 2]
    fold[nfft // 2] = cep[nfft // 2]
    return np.fft.irfft(np.exp(np.fft.rfft(fold)), nfft)


# Cabinet IR: interpolate the voicing's dB curve over a log-frequency axis, optionally tilt it, convert to a min-phase IR.
def cab_ir(sr, voicing="4x12", length=2048, brightness=0.0):
    """Cabinet IR (length,) from an EQ curve. brightness in [-1,1] tilts +-6 dB."""
    pts = np.array(CAB_VOICINGS[voicing], dtype=np.float64)
    nfft = 8192
    f = np.fft.rfftfreq(nfft, 1 / sr)
    db = np.interp(np.log2(np.maximum(f, 1.0)), np.log2(pts[:, 0]), pts[:, 1])
    # brightness tilts the response by up to +-6 dB around 1 kHz.
    db = db + brightness * 6.0 * np.clip(np.log2(np.maximum(f, 20) / 1000.0) / 3.0, -1, 1)
    h = min_phase_from_magnitude(10 ** (db / 20), nfft)[:length].copy()
    # Fade the end of the IR to zero so truncation doesn't ring.
    fade = max(length // 4, 1)
    h[-fade:] *= np.cos(0.5 * np.pi * np.arange(fade) / fade) ** 2
    ref = np.abs(np.fft.rfft(h, nfft))
    band = (f > 200) & (f < 3000)
    # Normalise so the 200 Hz - 3 kHz region has about unity gain.
    h /= np.mean(ref[band]) + 1e-12
    return h
