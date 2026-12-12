"""2x oversampling with a polyphase Kaiser-windowed FIR (streaming).

Nonlinear waveshaping creates harmonics above Nyquist that fold back
(alias) as inharmonic tones.  Running the nonlinearity at twice the sample
rate moves the fold-over point up, and the down-sampling low-pass removes
most of those harmonics before they can alias.

Up-sampling by 2 = zero-stuffing + low-pass; the zero samples make half the
FIR taps useless, so the filter is split into its even and odd *polyphase*
branches, one per output phase.  Down-sampling uses the transpose of the same
structure.  Each branch keeps its own history so blocks of any size give the
same output.  Total latency is ``latency`` samples at the base rate.
"""
import numpy as np
from scipy.signal import firwin

# 47-tap Kaiser-window FIR low-pass; cutoff at 96% of the original Nyquist keeps the audio band, rejects the images.
NUMTAPS = 47
_H = firwin(NUMTAPS, 0.5 * 0.96, window=("kaiser", 8.0))  # cutoff rel. to hi-rate Nyquist
# Normalise to unity gain at DC.
_H = _H / _H.sum()


# Streaming 2x up/down sampler. up() then down() around a nonlinearity gives a block of the original length.
class Oversampler2x:
    # Delay added by the up+down filters, in base-rate samples.
    latency = (NUMTAPS - 1) / 2.0  # base-rate samples for up + down

    def __init__(self, channels):
        self.C = channels
        h = _H
        # Polyphase split: even and odd taps. Gain 2 makes up for the energy lost by inserting zeros.
        self.h_up = [2.0 * h[0::2], 2.0 * h[1::2]]   # gain 2 compensates zero stuffing
        self.h_dn = [h[0::2], h[1::2]]
        self.reset()

    # Per-branch input history (so block boundaries are invisible) and the carried last odd sample.
    def reset(self):
        C = self.C
        self.hist_up = [np.zeros((C, len(h) - 1)) for h in self.h_up]
        self.hist_dn = [np.zeros((C, len(h) - 1)) for h in self.h_dn]
        self.uo_last = np.zeros(C)

    @staticmethod
    # FIR across block boundaries: prepend the saved history, convolve in 'valid' mode, then save the new tail.
    def _fir(hist, x, h, out):
        """Streaming FIR: out[i] = sum_j h[j] x[i-j], updating hist."""
        for c in range(x.shape[0]):
            ext = np.concatenate((hist[c], x[c]))
            out[c] = np.convolve(ext, h, "valid")
            if hist.shape[1]:
                hist[c] = ext[len(ext) - hist.shape[1]:]
        return out

    # Each polyphase branch fills every other output sample (even/odd).
    def up(self, x):
        C, n = x.shape
        y = np.empty((C, 2 * n))
        ph = np.empty((C, n))
        for p in (0, 1):
            self._fir(self.hist_up[p], x, self.h_up[p], ph)
            y[:, p::2] = ph
        return y

    # Decimate by 2 with the transposed structure; the odd branch uses a one-sample-delayed copy (uo_s) to line up the phases.
    def down(self, u):
        C, m = u.shape
        n = m // 2
        ue, uo = u[:, 0::2], u[:, 1::2]
        uo_s = np.concatenate((self.uo_last[:, None], uo[:, :-1]), axis=1)
        self.uo_last = uo[:, -1].copy()
        a = np.empty((C, n))
        b = np.empty((C, n))
        self._fir(self.hist_dn[0], ue, self.h_dn[0], a)
        self._fir(self.hist_dn[1], uo_s, self.h_dn[1], b)
        return a + b
