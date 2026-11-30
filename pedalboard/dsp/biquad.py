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

KINDS = ("lowpass", "highpass", "bandpass", "notch", "allpass", "peaking",
         "lowshelf", "highshelf")


def rbj(kind, f0, sr, q=0.7071, gain_db=0.0):
    """Vectorised RBJ coefficients -> array (5, m): b0, b1, b2, a1, a2 (a0 already divided out).

    TODO(YOU): implement from the Audio EQ Cookbook for every kind in KINDS
    ('lowpass', 'highpass', 'bandpass', 'notch', 'allpass', 'peaking', 'lowshelf', 'highshelf').
    f0, q and gain_db may be arrays with one value per sample (a smoothed parameter): return one coefficient
    column per sample (m == n), or a single column (m == 1) when they are all scalars. Clip f0 below Nyquist.
    BiquadChain below (provided) runs the sections and keeps the filter state between blocks.
    Starting point: coursework/karplus_strong.py ks_filter (same per-sample difference-equation form).
    Check against scipy.signal.freqz / the plot in demos/plot_responses.py.
    """
    raise NotImplementedError("TODO(YOU): rbj() cookbook coefficients")


@jit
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

    def coeffs(self, f0, q=0.7071, gain_db=0.0):
        S = len(self.kinds)

        def per(v):
            return list(v) if isinstance(v, (list, tuple)) else [v] * S

        f0, q, g = per(f0), per(q), per(gain_db)
        cs = [rbj(k, f0[s], self.sr, q[s], g[s]) for s, k in enumerate(self.kinds)]
        return cs

    def run(self, x, y, f0, q=0.7071, gain_db=0.0):
        """Filter x (C, n) into y (C, n) (y may be x)."""
        cs = self.coeffs(f0, q, gain_db)
        src = x
        for s, co in enumerate(cs):
            biquad_run(src, co, self.z[:, s], y)
            src = y
        return y

    def response(self, freqs, f0, q=0.7071, gain_db=0.0):
        """Magnitude response (dB) of the (static) cascade at ``freqs`` Hz."""
        return 20 * np.log10(np.abs(cascade_response(self.coeffs(f0, q, gain_db), freqs, self.sr)) + 1e-30)


def section_response(co, freqs, sr):
    """Complex frequency response of one section (uses its first column)."""
    w = 2 * np.pi * np.asarray(freqs, dtype=np.float64) / sr
    z1, z2 = np.exp(-1j * w), np.exp(-2j * w)
    b0, b1, b2, a1, a2 = co[:, 0]
    return (b0 + b1 * z1 + b2 * z2) / (1 + a1 * z1 + a2 * z2)


def cascade_response(cos, freqs, sr):
    h = 1.0
    for co in cos:
        h = h * section_response(co, freqs, sr)
    return h
