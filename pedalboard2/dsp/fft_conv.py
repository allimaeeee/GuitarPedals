"""Zero-latency uniformly partitioned FFT convolution (streaming).

Convolving a long impulse response h (length L) with a live signal block by
block.  The IR is cut into partitions of P samples.

* Partition 0 (taps 0..P-1) is done directly in the time domain, so the
  output has **no latency**.
* Partitions k >= 1 are done in the frequency domain.  Every time P input
  samples have arrived, the newest input block is zero-padded to 2P, FFT'd,
  and pushed on a frequency-domain delay line (FDL).  The product of the FDL
  entry that is k blocks old with the spectrum of partition k, summed over k,
  is the contribution of all later taps to the *next* output block, so it is
  ready before it is needed.  The 2P-long inverse FFT has an overlap-add tail
  that is carried to the following block.

Cost per sample ~ P (direct head) + L/P (spectral multiply-add), minimised
near P = sqrt(L).  Block-size independent: the process() call may be given any
number of samples.  Output equals ``np.convolve(x, h)[:len(x)]`` to float error.

Spectral accumulate is a numba kernel when numba is present.
"""
import numpy as np

from ._jit import HAVE_NUMBA, jit


@jit
# Complex multiply-accumulate over all partitions: sum_k ring[k] * hrev[k] for each frequency bin.
def _cmac(ring, hrev, acc):
    """acc[c,b] = sum_k ring[c,k,b] * hrev[c,k,b]  (complex)."""
    C, K, B = ring.shape
    for c in range(C):
        for b in range(B):
            acc[c, b] = 0.0
        for k in range(K):
            for b in range(B):
                acc[c, b] += ring[c, k, b] * hrev[c, k, b]


# Streaming convolver. P is the partition (hop) size: smaller = less work per hop but more partitions.
class PartitionedConvolver:
    def __init__(self, ir, channels, P=256):
        ir = np.asarray(ir, dtype=np.float64)
        if ir.ndim == 1:
            ir = np.tile(ir, (channels, 1))
        if ir.shape[0] != channels:
            raise ValueError("ir must have one row per channel (or be 1-D)")
        self.C, self.P = channels, P
        L = ir.shape[1]
        nparts = max(1, int(np.ceil(L / P)))
        # Zero-pad the IR to a whole number of partitions.
        pad = np.zeros((channels, nparts * P))
        pad[:, :L] = ir
        # h0 = first partition, convolved directly in the time domain (this is what gives zero latency).
        self.h0 = np.ascontiguousarray(pad[:, :P])
        self.K = nparts - 1
        self.latency = 0
        if self.K:
            blocks = pad[:, P:].reshape(channels, self.K, P)
            # Spectrum of every later partition, computed once up front (zero-padded to 2P).
            H = np.fft.rfft(blocks, 2 * P, axis=2)               # (C,K,P+1)
            # Reversed so index k lines up with the k-blocks-old input spectrum.
            self.hrev = np.ascontiguousarray(H[:, ::-1, :])      # oldest-first pairing
            # Frequency-domain delay line of past input spectra. Stored twice (2K) so a window of K entries is always contiguous.
            self.ring = np.zeros((channels, 2 * self.K, P + 1), dtype=np.complex128)
            self.acc = np.zeros((channels, P + 1), dtype=np.complex128)
        self.reset()

    # Clear all history: input buffer, pending output tail, overlap-add carry, spectra.
    def reset(self):
        C, P = self.C, self.P
        self.inbuf = np.zeros((C, P))
        self.fill = 0
        self.tail = np.zeros((C, P))
        self.tpos = 0
        self.hist = np.zeros((C, P - 1))
        self.overlap = np.zeros((C, P))
        self.rp = 0
        if self.K:
            self.ring[:] = 0

    # Once P new samples have arrived: FFT them, store the spectrum, and compute the next block's late-reverb contribution.
    def _hop(self):
        P, K = self.P, self.K
        if not K:
            return
        X = np.fft.rfft(self.inbuf, 2 * P, axis=1)
        self.ring[:, self.rp, :] = X
        self.ring[:, self.rp + K, :] = X
        self.rp = (self.rp + 1) % K
        # The K most recent spectra in oldest-to-newest order, multiplied by the partition spectra and summed.
        s = self.ring[:, self.rp:self.rp + K, :]
        if HAVE_NUMBA:
            _cmac(s, self.hrev, self.acc)
            acc = self.acc
        else:
            acc = np.einsum("ckb,ckb->cb", s, self.hrev)
        y = np.fft.irfft(acc, 2 * P, axis=1)
        # Overlap-add: first half is output for the next block, second half carries over.
        self.tail = y[:, :P] + self.overlap
        self.overlap = y[:, P:].copy()

    # Handle any number of samples: work in pieces that never cross a partition boundary.
    def process(self, x, out=None):
        C, n = x.shape
        P = self.P
        if out is None:
            out = np.empty((C, n))
        done = 0
        while done < n:
            c = min(n - done, P - self.fill)
            seg = x[:, done:done + c]
            # Direct time-domain convolution with the first partition (history carries across pieces).
            for ch in range(C):
                ext = np.concatenate((self.hist[ch], seg[ch]))
                out[ch, done:done + c] = np.convolve(ext, self.h0[ch], "valid")
                self.hist[ch] = ext[len(ext) - (P - 1):]
            # Add the late-reverb part computed by the last hop.
            out[:, done:done + c] += self.tail[:, self.tpos:self.tpos + c]
            self.tpos += c
            self.inbuf[:, self.fill:self.fill + c] = seg
            self.fill += c
            # A full partition has arrived: run the FFT work for the next block.
            if self.fill == P:
                self._hop()
                self.fill = 0
                self.tpos = 0
            done += c
        return out
