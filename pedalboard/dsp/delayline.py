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


@jit
# DIFFERS from pedalboard2/: identical algorithm; pedalboard2 has shorter docstrings.
def modulated_delay_kernel(x, buf, wpos, d, y):
    """Feed-forward modulated delay (for the Chorus): y[c,i] = x delayed by d[c,i] samples.

    x is (C, n), buf is (C, L) with L a power of two, d is (C, n) in samples, y is the output (C, n).
    Returns the new write position (the caller stores it, so blocks join seamlessly).
    """
    C, n = x.shape
    mask = buf.shape[1] - 1
    for i in range(n):
        for c in range(C):
            y[c, i] = read_hermite(buf[c], wpos, d[c, i], mask)   # read first: d samples behind the write head
            buf[c, wpos & mask] = x[c, i]                         # then write the new sample
        wpos += 1
    return wpos


@jit
def feedback_delay_kernel(x, buf, wpos, d, fb, lpa, lps, pingpong, y):
    """Feedback delay (for the Delay pedal): echoes that repeat and get darker.

    x (C, n), buf (C, L) ring buffer, d / fb / lpa are per-sample arrays of length n or 1 (delay in
    samples, feedback gain, one-pole low-pass coefficient), lps (C,) is the low-pass state, y (C, n) is the output.
    Like Karplus-Strong: y[n] = x[n] + g * lowpass(y[n - M]).  The loop signal is 2*tanh(fb*s/2), which has gain
    fb for small signals but is bounded by +-2, so the loop cannot blow up when fb >= 1.
    With pingpong (stereo) the input enters line 0 and each line feeds the other.
    Returns the new wpos.
    """
    C, n = x.shape
    mask = buf.shape[1] - 1
    f = np.zeros(C)                                   # what each line feeds back this sample
    for i in range(n):
        di = d[i] if d.shape[0] > 1 else d[0]
        fbi = fb[i] if fb.shape[0] > 1 else fb[0]
        ai = lpa[i] if lpa.shape[0] > 1 else lpa[0]
        for c in range(C):
            w = read_hermite(buf[c], wpos, di, mask)  # the echo: what was written di samples ago
            y[c, i] = w
            lps[c] = (1.0 - ai) * w + ai * lps[c]     # one-pole low-pass in the loop: each repeat is darker
            f[c] = 2.0 * np.tanh(0.5 * fbi * lps[c])
        if pingpong and C == 2:
            xm = 0.5 * (x[0, i] + x[1, i])
            buf[0, wpos & mask] = xm + f[1]           # line 0 hears the input and line 1's echo
            buf[1, wpos & mask] = f[0]                # line 1 hears only line 0's echo
        else:
            for c in range(C):
                buf[c, wpos & mask] = x[c, i] + f[c]
        wpos += 1
    return wpos
