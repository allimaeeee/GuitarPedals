"""Core abstractions: Param (smoothed parameter) and Pedal (stateful block processor).

Conventions
-----------
* Audio blocks are ``(channels, n)`` float64 arrays (float32 is accepted and
  converted).  ``Pedal.process`` returns a float64 array that may be a *view
  into the pedal's internal buffer*: it is valid until the next call.
* ``process`` never modifies its input.
* State persists across blocks; any block partition of a signal gives the
  same output to ~1e-12 (tested for every pedal).

Parameter smoothing
-------------------
A continuous parameter moves towards its target with a one-pole filter,
``c[n] = t + (c[n-1] - t) * a``, ``a = exp(-1/(tau*sr))``.  Within a block the
target is constant, so the whole block is evaluated in closed form,
``c[i] = t + (c0 - t) * a**(i+1)``, with a precomputed table of powers: no
Python loop and no allocation.  Because it is the exact solution of the same
recursion, splitting a block anywhere changes nothing.

Switching (discrete or structural) parameters
---------------------------------------------
Parameters that cannot be smoothed (a mode choice, a reverb decay that
rebuilds an impulse response) are flagged ``switch=True``.  Changing one makes
a deep copy of the pedal ("shadow") that keeps running with the *old* setting
while the live pedal uses the new one; the two outputs are cross-faded over
``switch_ms``.  Bypass is a 10 ms linear cross-fade between dry and wet.
"""
import copy

import numpy as np

# Maps class name -> pedal class so presets (JSON) can name a pedal by string.
REGISTRY = {}


def register(cls):
    """Class decorator: make a pedal class loadable by name from JSON presets."""
    REGISTRY[cls.__name__] = cls
    return cls


# Length of the dry/wet cross-fade when a pedal is bypassed or re-enabled (avoids clicks).
BYPASS_MS = 10.0
# Length of the cross-fade between old and new settings for switch=True params.
SWITCH_MS = 30.0


# One tweakable knob: holds the target value and smooths the audible value toward it.
class Param:
    def __init__(self, name, default, min=None, max=None, unit="", smoothing_ms=20.0,
                 log=False, choices=None, switch=None, test_range=None, test_tol=1.5):
        # Static description of the knob: name, default, units and allowed range.
        self.name, self.default, self.unit = name, default, unit
        self.min, self.max = min, max
        # Choice params (e.g. a mode name) are discrete, so they are never smoothed.
        self.choices = list(choices) if choices is not None else None
        self.smoothing_ms = 0.0 if self.choices is not None else smoothing_ms
        self.log = log and self.choices is None
        # choice params cross-fade by default; pass switch=False to apply them immediately
        self.switch = (self.choices is not None) if switch is None else bool(switch)
        self.test_range = test_range  # (lo, hi) to sweep in click tests, default (min, max)
        self.test_tol = test_tol      # allowed step ratio vs static output in click tests
        # value = the target set by the user; _cur = the smoothed value actually in use (log domain if log=True).
        self.value = default
        self.settled = True
        self._cur = self._fwd(default) if self.choices is None else None
        # _a = per-sample smoothing pole; _pow = a**1..a**max_block table; _buf = reusable output array (no allocation per block).
        self._a = 0.0
        self._pow = None
        self._buf = None

    # -- domain helpers (log params are smoothed in the log domain)
    # Map a value into the domain where smoothing happens: log for frequency-like params so sweeps sound even.
    def _fwd(self, v):
        return float(np.log(v)) if self.log else float(v)

    # Called once the sample rate and max block size are known: precompute the smoothing table.
    def prepare(self, sr, max_block):
        self.sr = sr
        if self.choices is None:
            self._a = float(np.exp(-1.0 / (self.smoothing_ms * 1e-3 * sr))) if self.smoothing_ms > 0 else 0.0
            self._pow = self._a ** np.arange(1, max_block + 1) if self._a > 0 else None
            self._buf = np.empty(max_block)
            self._cur = self._fwd(self.value)
            self.settled = True

    # Validate/clamp a requested value to the param's range or choice list.
    def coerce(self, v):
        if self.choices is not None:
            if v not in self.choices:
                raise ValueError(f"{self.name}: {v!r} not in {self.choices}")
            return v
        v = float(v)
        if self.min is not None:
            v = max(v, self.min)
        if self.max is not None:
            v = min(v, self.max)
        return v

    def set(self, v):
        self.value = self.coerce(v)

    # Fast path: already at the target (or no smoothing), so fill the buffer with a constant.
    def tick(self, n, collapse=False):
        """Smoothed values for the next ``n`` samples -> float64 array.

        With ``collapse=True`` a settled parameter returns a length-1 array
        (kernels broadcast it), which lets coefficient computation be done
        once per block instead of once per sample.
        """
        t = self._fwd(self.value)
        c0 = self._cur
        if self._a == 0.0 or c0 == t:
            self._cur = t
            self.settled = True
            val = np.exp(t) if self.log else t
            if collapse:
                self._buf[0] = val
                return self._buf[:1]
            self._buf[:n] = val
            return self._buf[:n]
        # Still gliding: closed-form evaluation c[i] = t + (c0 - t) * a**(i+1) for the whole block at once.
        buf = self._buf[:n]
        np.multiply(self._pow[:n], c0 - t, out=buf)
        buf += t
        # Remember where the glide ended so the next block continues from here.
        end = buf[n - 1]
        self._cur = end
        # Close enough to the target: snap to it and mark settled so later blocks use the fast path.
        if abs(end - t) < 1e-10 * (1.0 + abs(t)):
            self._cur = t
            self.settled = True
        else:
            self.settled = False
        if self.log:
            np.exp(buf, out=buf)
        return buf

    # Jump immediately to the target (used on reset / initial set, no glide).
    def snap(self):
        if self.choices is None:
            self._cur = self._fwd(self.value)
            self.settled = True


# A pedal owns its params, handles bypass and switch cross-fades, and delegates the actual DSP to _process.
class Pedal:
    """Base class for all effects.  Subclasses implement ``_setup``,
    ``_prepare``, ``_reset`` and ``_process`` (see pedals/gain.py)."""

    # Mono-in -> stereo-out pedals (chorus, reverb, ...) set this True.
    stereo_out = False  # mono-in -> stereo-out pedals set this True

    def __init__(self, name=None, **params):
        # Identity and control state: name, bypass flag, sample rate, block size, channel counts.
        self.name = name or type(self).__name__.lower()
        self.params = {}
        self.bypass = False
        self.sr = None
        self.max_block = 0
        self.in_channels = 0
        self.nch = 0
        # _bmix = current wet amount (1 = fully on, 0 = bypassed); changes gradually for the bypass cross-fade.
        self._bmix = 1.0
        # _shadow = frozen copy of the pedal with the OLD settings, alive only during a switch cross-fade.
        self._shadow = None
        self._sw_pos = self._sw_total = 0
        self._prepared = False
        # Subclass declares its params here; keyword args then override the defaults.
        self._setup()
        for k, v in params.items():
            self.set_param(k, v, _init=True)

    # ---- subclass API ---------------------------------------------------
    # Subclass hooks: _setup declares params, _prepare allocates buffers, _reset clears state, _process does the DSP.
    def _setup(self):
        pass

    def _prepare(self):
        pass

    def _reset(self):
        pass

    def _process(self, x, n):
        raise NotImplementedError

    # Extra constructor arguments a preset must store to rebuild this pedal (most pedals have none).
    def config(self):
        """Constructor kwargs needed to rebuild this pedal (besides params)."""
        return {}

    # ---- parameters -----------------------------------------------------
    # Declare a new Param on this pedal (called from _setup).
    def add(self, name, default, **kw):
        p = Param(name, default, **kw)
        self.params[name] = p
        return p

    # Change a parameter. Smooth params just retarget; switch params fork a shadow pedal first so the change cross-fades.
    def set_param(self, name, value, _init=False):
        if name not in self.params:
            raise KeyError(f"{self.name}: no parameter {name!r} (have {list(self.params)})")
        p = self.params[name]
        if p.switch and self._prepared and not _init:
            if p.coerce(value) != p.value:
                self._begin_switch()   # shadow keeps the old setting
                p.set(value)
                self._on_switch(name)
            return
        p.set(value)
        if _init and self._prepared:
            p.snap()

    # Hook for subclasses to rebuild expensive things (impulse responses, tables) after a switch param changed.
    def _on_switch(self, name):
        """Called after a switch param changed (rebuild IRs etc.)."""

    def get_param(self, name):
        return self.params[name].value

    # Deep-copy this pedal (with its old settings and running state) to play out the old sound while crossfading.
    def _begin_switch(self):
        if self._shadow is None:
            sh = copy.deepcopy(self)
            sh._shadow = None
            self._shadow = sh
            self._sw_pos = 0
            self._sw_total = max(int(SWITCH_MS * 1e-3 * self.sr), 1)

    # ---- lifecycle ------------------------------------------------------
    # Number of output channels given the input channels.
    def out_channels(self, in_ch):
        return 2 if self.stereo_out else in_ch

    # Allocate all buffers for the chosen sample rate / block size / channel count, then reset state.
    def prepare(self, sr, max_block, channels):
        self.sr, self.max_block, self.in_channels = int(sr), int(max_block), int(channels)
        self.nch = self.out_channels(channels)
        for p in self.params.values():
            p.prepare(self.sr, self.max_block)
        self._out = np.zeros((self.nch, self.max_block))
        self._mixbuf = np.zeros((self.nch, self.max_block))
        self._swbuf = np.zeros((self.nch, self.max_block))
        self._ramp = np.arange(1, self.max_block + 1, dtype=np.float64)
        self._bstep = 1.0 / max(BYPASS_MS * 1e-3 * self.sr, 1.0)
        self._bmix = 0.0 if self.bypass else 1.0
        self._shadow = None
        self._prepared = True
        self._prepare()
        self._reset()
        return self

    # Clear all state (delay lines, filters, glides) as if freshly prepared.
    def reset(self):
        self._shadow = None
        self._bmix = 0.0 if self.bypass else 1.0
        for p in self.params.values():
            p.snap()
        self._reset()

    def set_bypass(self, flag):
        self.bypass = bool(flag)

    # ---- processing -----------------------------------------------------
    # Public entry point: accepts mono or multi-channel float arrays of any length and always returns (nch, n) float64.
    def process(self, x):
        x = np.asarray(x)
        if x.dtype != np.float64:
            x = x.astype(np.float64)
        if x.ndim == 1:
            x = x[None, :]
        rows, n = x.shape
        if not self._prepared:
            raise RuntimeError(f"{self.name}: call prepare() first")
        # More input channels than prepared for: re-prepare; fewer: duplicate the first channel.
        if rows > self.in_channels:
            self.prepare(self.sr, self.max_block, rows)
        elif rows < self.in_channels:
            x = np.broadcast_to(x[:1], (self.in_channels, n))
        # Short blocks go straight through; long ones are split into max_block-sized chunks.
        if n <= self.max_block:
            return self._block(x, n)
        out = np.empty((self.nch, n))
        for s in range(0, n, self.max_block):
            e = min(s + self.max_block, n)
            out[:, s:e] = self._block(x[:, s:e], e - s)
        return out

    # Process one block of at most max_block samples, applying bypass cross-fade.
    def _block(self, x, n):
        nch = self.nch
        xin = x if x.shape[0] == nch else np.broadcast_to(x[:1], (nch, n))
        # Target wet amount: 0 when bypassed, 1 when active.
        tgt = 0.0 if self.bypass else 1.0
        # Fully bypassed and settled: return the input untouched at zero cost.
        if self._bmix == 0.0 and tgt == 0.0 and self._shadow is None:
            return xin
        k = n
        if tgt == 0.0 and self._bmix > 0.0 and self._shadow is None:
            # Stop running the wet path at the exact sample the fade-out ends, so the
            # state left behind does not depend on how the signal was split into blocks.
            k = min(n, int(np.ceil(self._bmix / self._bstep - 1e-9)))
        # wet = processed signal (including any switch cross-fade).
        wet = self._run(xin[:, :k], k)
        # Fully active and settled: no mixing needed.
        if self._bmix == 1.0 and tgt == 1.0:
            return wet
        # bypass cross-fade: linear ramp of the wet amount towards the target
        # Per-sample mix ramp moving _bmix linearly toward the target.
        m = np.clip(self._bmix + np.sign(tgt - self._bmix) * self._bstep * self._ramp[:k], 0.0, 1.0)
        # out = dry + (wet - dry) * m, computed in place to avoid allocating.
        out = self._mixbuf[:, :n]
        o = out[:, :k]
        np.subtract(wet, xin[:, :k], out=o)
        o *= m
        o += xin[:, :k]
        if k < n:
            out[:, k:] = xin[:, k:]
        self._bmix = float(m[-1]) if k == n or tgt == 1.0 else 0.0
        return out

    # Run the real DSP; during a switch, also run the old-setting shadow and blend old -> new.
    def _run(self, xin, n):
        """Processing incl. switch cross-fade against the shadow pedal."""
        wet = self._process(xin, n)
        sh = self._shadow
        if sh is None:
            return wet
        old = sh._process(xin, n)
        # pos ramps 0 -> 1 over SWITCH_MS: 0 = all old sound, 1 = all new.
        pos = np.minimum((self._sw_pos + self._ramp[:n]) / self._sw_total, 1.0)
        out = self._swbuf[:, :n]
        np.subtract(wet, old, out=out)
        out *= pos
        out += old
        self._sw_pos += n
        if self._sw_pos >= self._sw_total:
            self._shadow = None
        return out
