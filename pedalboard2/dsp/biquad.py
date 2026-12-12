"""Biquad filters from the RBJ "Audio EQ Cookbook".

Robert Bristow-Johnson, *Cookbook formulae for audio EQ biquad filter
coefficients*.  Each second-order section is

    y[n] = b0 x[n] + b1 x[n-1] + b2 x[n-2] - a1 y[n-1] - a2 y[n-2]

(with a0 normalised to 1) and is run in transposed direct form II, which has
good numerical behaviour in float64 and only two state values per channel.

Coefficients are computed *vectorised* from arrays, so a smoothed parameter
(an array with one value per sample) gives a coefficient set per sample and
automation is click-free.  Coefficient arrays have shape ``(5, m)`` with
``m == n`` (time-varying) or ``m == 1`` (static, broadcast).
"""
import numpy as np

from ._jit import HAVE_NUMBA, jit

# All the filter types the cookbook supports.
KINDS = ("lowpass", "highpass", "bandpass", "notch", "allpass", "peaking",
         "lowshelf", "highshelf")


# Compute normalised coefficients [b0, b1, b2, a1, a2] (a0 divided out) for any filter kind.
def rbj(kind, f0, sr, q=0.7071, gain_db=0.0):
    """Vectorised RBJ coefficients -> array (5, m): b0, b1, b2, a1, a2."""
    f0, q, gain_db = np.broadcast_arrays(
        np.atleast_1d(np.asarray(f0, dtype=np.float64)),
        np.atleast_1d(np.asarray(q, dtype=np.float64)),
        np.atleast_1d(np.asarray(gain_db, dtype=np.float64)))
    # Keep the cutoff inside (1 Hz, ~Nyquist) and Q positive so the filter stays stable.
    f0 = np.clip(f0, 1.0, 0.49 * sr)
    q = np.maximum(q, 1e-3)
    # w0 = normalised angular frequency, alpha = bandwidth term, A = amplitude for the shelf/peaking gain.
    w0 = 2.0 * np.pi * f0 / sr
    cw, sw = np.cos(w0), np.sin(w0)
    alpha = sw / (2.0 * q)
    A = 10.0 ** (gain_db / 40.0)
    if kind == "lowpass":
        b0, b1, b2 = (1 - cw) / 2, 1 - cw, (1 - cw) / 2
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    elif kind == "highpass":
        b0, b1, b2 = (1 + cw) / 2, -(1 + cw), (1 + cw) / 2
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    # DIFFERS from pedalboard/: same maths. pedalboard/ writes the constant terms via a separate ones array (`one`) instead of `1 + 0 * cw`,
    # and has a longer docstring.
    elif kind == "bandpass":  # constant 0 dB peak gain
        b0, b1, b2 = alpha, 0 * cw, -alpha
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    elif kind == "notch":
        b0, b1, b2 = 1 + 0 * cw, -2 * cw, 1 + 0 * cw
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    elif kind == "allpass":
        b0, b1, b2 = 1 - alpha, -2 * cw, 1 + alpha
        a0, a1, a2 = 1 + alpha, -2 * cw, 1 - alpha
    elif kind == "peaking":
        b0, b1, b2 = 1 + alpha * A, -2 * cw, 1 - alpha * A
        a0, a1, a2 = 1 + alpha / A, -2 * cw, 1 - alpha / A
    elif kind in ("lowshelf", "highshelf"):
        beta = 2.0 * np.sqrt(A) * alpha
        if kind == "lowshelf":
            b0 = A * ((A + 1) - (A - 1) * cw + beta)
            b1 = 2 * A * ((A - 1) - (A + 1) * cw)
            b2 = A * ((A + 1) - (A - 1) * cw - beta)
            a0 = (A + 1) + (A - 1) * cw + beta
            a1 = -2 * ((A - 1) + (A + 1) * cw)
            a2 = (A + 1) + (A - 1) * cw - beta
        else:
            b0 = A * ((A + 1) + (A - 1) * cw + beta)
            b1 = -2 * A * ((A - 1) + (A + 1) * cw)
            b2 = A * ((A + 1) + (A - 1) * cw - beta)
            a0 = (A + 1) - (A - 1) * cw + beta
            a1 = 2 * ((A - 1) - (A + 1) * cw)
            a2 = (A + 1) - (A - 1) * cw - beta
    else:
        raise ValueError(f"unknown biquad kind {kind!r}")
    return np.stack([b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0])


@jit
# Transposed direct-form II, one sample at a time; coefficients can change every sample (m > 1).
def _biquad_kernel(x, co, z, y):
    C, n = x.shape
    m = co.shape[1]
    for i in range(n):
        j = i if m > 1 else 0
        b0, b1, b2, a1, a2 = co[0, j], co[1, j], co[2, j], co[3, j], co[4, j]
        for c in range(C):
            xi = x[c, i]
            yi = b0 * xi + z[c, 0]
            z[c, 0] = b1 * xi - a1 * yi + z[c, 1]
            z[c, 1] = b2 * xi - a2 * yi
            y[c, i] = yi


# Without numba, a static filter is fastest through scipy's lfilter; otherwise use the kernel.
def biquad_run(x, co, z, y):
    """Run one section over x (C, n) into y; z (C, 2) is updated in place."""
    if not HAVE_NUMBA and co.shape[1] == 1:  # fast scipy path for static filters
        from scipy.signal import lfilter
        b = co[:3, 0]
        a = np.array([1.0, co[3, 0], co[4, 0]])
        for c in range(x.shape[0]):
            y[c], z[c] = lfilter(b, a, x[c], zi=z[c])
        return y
    _biquad_kernel(x, np.ascontiguousarray(co), z, y)
    return y


# Holds the state for a series of sections; z[channel, section, 2] persists between blocks.
class BiquadChain:
    """A cascade of RBJ sections with persistent per-channel state.

    ``kinds`` is a list such as ``["lowshelf", "peaking", "highshelf"]``.  Each
    call to :meth:`run` passes frequency / Q / gain for every section, either
    as scalars (static) or as per-sample arrays (smoothed automation).
    """

    def __init__(self, kinds, sr, channels):
        self.kinds = list(kinds)
        self.sr = sr
        self.z = np.zeros((channels, len(self.kinds), 2))

    def reset(self):
        self.z[:] = 0

    # Accept scalars (same for every section) or lists (one value per section).
    def coeffs(self, f0, q=0.7071, gain_db=0.0):
        S = len(self.kinds)

        def per(v):
            return list(v) if isinstance(v, (list, tuple)) else [v] * S

        f0, q, g = per(f0), per(q), per(gain_db)
        cs = [rbj(k, f0[s], self.sr, q[s], g[s]) for s, k in enumerate(self.kinds)]
        return cs

    # Run each section in turn; after the first, the filter reads from its own output buffer.
    def run(self, x, y, f0, q=0.7071, gain_db=0.0):
        """Filter x (C, n) into y (C, n) (y may be x)."""
        cs = self.coeffs(f0, q, gain_db)
        src = x
        for s, co in enumerate(cs):
            biquad_run(src, co, self.z[:, s], y)
            src = y
        return y

    # Frequency response in dB, for plotting.
    def response(self, freqs, f0, q=0.7071, gain_db=0.0):
        """Magnitude response (dB) of the (static) cascade at ``freqs`` Hz."""
        return 20 * np.log10(np.abs(cascade_response(self.coeffs(f0, q, gain_db), freqs, self.sr)) + 1e-30)


# Evaluate H(z) on the unit circle at the given frequencies.
def section_response(co, freqs, sr):
    """Complex frequency response of one section (uses its first column)."""
    w = 2 * np.pi * np.asarray(freqs, dtype=np.float64) / sr
    z1, z2 = np.exp(-1j * w), np.exp(-2j * w)
    b0, b1, b2, a1, a2 = co[:, 0]
    return (b0 + b1 * z1 + b2 * z2) / (1 + a1 * z1 + a2 * z2)


# Cascaded sections multiply their responses.
def cascade_response(cos, freqs, sr):
    h = 1.0
    for co in cos:
        h = h * section_response(co, freqs, sr)
    return h
