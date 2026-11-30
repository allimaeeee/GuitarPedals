"""Fractional delay line (ring buffer) with 4-point Hermite interpolation.

The buffer length is a power of two so wrapping is a bit-mask.  A read of
``d`` samples returns the value written ``d`` samples ago.  For integer ``d``
the read is exact (the interpolation weights collapse to the stored sample),
which is what makes delay times accurate to the sample.  For fractional ``d``
the cubic Hermite polynomial through the four neighbouring samples is used
(better high-frequency response than linear interpolation); it needs
``d >= 3`` for all four neighbours to be valid, so modulated delays should
stay above that.
"""
import numpy as np

from ._jit import jit


def pow2_at_least(n):
    return 1 << int(np.ceil(np.log2(max(int(n), 2))))


@jit
def read_hermite(row, wpos, d, mask):
    """Read ``d`` samples behind ``wpos`` (the index of the next write)."""
    p = wpos - d
    i = int(np.floor(p))
    f = p - i
    ym = row[(i - 1) & mask]
    y0 = row[i & mask]
    y1 = row[(i + 1) & mask]
    y2 = row[(i + 2) & mask]
    c1 = 0.5 * (y1 - ym)
    c2 = ym - 2.5 * y0 + 2.0 * y1 - 0.5 * y2
    c3 = 0.5 * (y2 - ym) + 1.5 * (y0 - y1)
    return ((c3 * f + c2) * f + c1) * f + y0


def modulated_delay_kernel(x, buf, wpos, d, y):
    """Feed-forward modulated delay (for the Chorus): y[c,i] = x delayed by d[c,i] samples.

    TODO(YOU): x is (C, n), buf is (C, L) with L a power of two, d is (C, n) in samples, y is the output (C, n).
    For each sample: read d samples behind the write position with read_hermite (above), then write x into the
    ring buffer and advance wpos.  Return the new wpos (the caller stores it, so blocks join seamlessly).
    Add @jit (from ._jit) once it is correct and the profiler says the Python loop is too slow.
    Starting point: coursework/karplus_strong.py task5_ks_block (ring-buffer state carried between blocks).
    """
    raise NotImplementedError("TODO(YOU): modulated_delay_kernel")


def feedback_delay_kernel(x, buf, wpos, d, fb, lpa, lps, pingpong, y):
    """Feedback delay (for the Delay pedal): echoes that repeat and get darker.

    TODO(YOU): x (C, n), buf (C, L) ring buffer, d / fb / lpa are per-sample arrays of length n or 1 (delay in
    samples, feedback gain, one-pole low-pass coefficient), lps (C,) is the low-pass state, y (C, n) is the output.
    For each sample: wet = read_hermite(buf, wpos, d); y = wet; low-pass the wet in the loop (lps), scale by fb,
    and write x + feedback back into the buffer.  Keep the loop bounded when fb >= 1 (saturate the feedback,
    e.g. 2*tanh(fb*s/2)).  With pingpong (stereo) the input enters line 0 and each line feeds the other.
    Return the new wpos.
    Starting point: coursework/karplus_strong.py ks_filter -- y[n] = x[n] + g*(y[n-M] + y[n-M-1])/2 is a
    feedback delay with a low-pass in the loop.
    """
    raise NotImplementedError("TODO(YOU): feedback_delay_kernel")
