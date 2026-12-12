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


# Smallest power of two >= n, so the ring buffer can wrap with a bit-mask instead of modulo.
def pow2_at_least(n):
    return 1 << int(np.ceil(np.log2(max(int(n), 2))))


@jit
# Cubic Hermite interpolation between the four samples around the read position (f = fractional part).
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
# Chorus/flanger style read: the delay can change every sample. Reads before writing so d may be small.
# DIFFERS from pedalboard/: identical algorithm; pedalboard/ has longer docstrings and per-line comments.
def modulated_delay_kernel(x, buf, wpos, d, y):
    """Feed-forward modulated delay: y[c,i] = delayed x with delay d[c,i].

    x (C,n), buf (C,L), d (C,n) in samples.  Returns the new write position.
    """
    C, n = x.shape
    mask = buf.shape[1] - 1
    for i in range(n):
        for c in range(C):
            y[c, i] = read_hermite(buf[c], wpos, d[c, i], mask)
            buf[c, wpos & mask] = x[c, i]
        wpos += 1
    return wpos


@jit
# Echo core: read the delayed sample, filter it (damping), saturate it, and write it back with the new input.
def feedback_delay_kernel(x, buf, wpos, d, fb, lpa, lps, pingpong, y):
    """Feedback delay with a one-pole low-pass and a saturator in the loop.

    wet[c] is read ``d`` samples back; the loop signal is
    ``2*tanh(fb * lowpass(wet) / 2)`` (unity small-signal gain, hard bound of
    +-2, so the loop cannot blow up even at fb > 1).  With ``pingpong`` the
    input enters line 0 and each line feeds the other.
    """
    C, n = x.shape
    mask = buf.shape[1] - 1
    # f = this sample's feedback signal for each channel.
    f = np.zeros(C)
    for i in range(n):
        di = d[i] if d.shape[0] > 1 else d[0]
        fbi = fb[i] if fb.shape[0] > 1 else fb[0]
        ai = lpa[i] if lpa.shape[0] > 1 else lpa[0]
        for c in range(C):
            # Read the echo, output it, then low-pass it (lpa = damping coefficient) before feeding back.
            w = read_hermite(buf[c], wpos, di, mask)
            y[c, i] = w
            lps[c] = (1.0 - ai) * w + ai * lps[c]
            f[c] = 2.0 * np.tanh(0.5 * fbi * lps[c])
        # Ping-pong: input goes into the left line and each line feeds the OTHER one, so echoes bounce between sides.
        if pingpong and C == 2:
            xm = 0.5 * (x[0, i] + x[1, i])
            buf[0, wpos & mask] = xm + f[1]
            buf[1, wpos & mask] = f[0]
        else:
            for c in range(C):
                buf[c, wpos & mask] = x[c, i] + f[c]
        wpos += 1
    return wpos
