"""Board (series chain with click-free re-routing), Parallel node, presets.

Re-routing without clicks
-------------------------
``set_order`` keeps the *old* chain running as a deep-copied "shadow" (so it
has independent, frozen-at-the-switch state), runs the *new* chain in
parallel on the same input, and blends the two with an equal-power
cross-fade (old * cos, new * sin) over ``crossfade_ms``.
"""
import copy
import json

import numpy as np

from .core import REGISTRY, Pedal, register


# Yield every pedal in a list, descending into the branches of Parallel nodes.
def _walk(pedals):
    for p in pedals:
        yield p
        if isinstance(p, Parallel):
            for b in p.branches:
                yield from _walk(b)


# Channel count after running `ch` channels through a chain (some pedals turn mono into stereo).
def _flow(pedals, ch):
    for p in pedals:
        ch = p.out_channels(ch)
    return ch


# Registered so presets can rebuild a Parallel by name, like any pedal.
@register
class Parallel(Pedal):
    """Split the input into branches (each a list of pedals) and sum them
    with per-branch gains: wet/dry blends, dual amps, etc.  An empty branch
    is a dry path.  Branch gains are smoothed parameters ``mix0, mix1, ...``."""

    # branches: list of pedal lists; mix: per-branch gains (default: equal split so the sum stays near unity).
    def __init__(self, branches, mix=None, name="parallel"):
        self.branches = [list(b) for b in branches]
        n = len(self.branches)
        self._init_mix = list(mix) if mix is not None else [1.0 / n] * n
        super().__init__(name)

    # One smoothed gain parameter per branch (mix0, mix1, ...).
    def _setup(self):
        for i, m in enumerate(self._init_mix):
            self.add(f"mix{i}", float(m), min=-4.0, max=4.0, smoothing_ms=20.0)

    # The widest branch decides the output channel count.
    def out_channels(self, in_ch):
        return max(_flow(b, in_ch) for b in self.branches)

    # Prepare each branch's pedals in sequence, tracking the channel count as it flows through the chain.
    def _prepare(self):
        for b in self.branches:
            ch = self.in_channels
            for p in b:
                p.prepare(self.sr, self.max_block, ch)
                ch = p.out_channels(ch)
        self._acc = np.zeros((self.nch, self.max_block))

    def _reset(self):
        for b in self.branches:
            for p in b:
                p.reset()

    # Run the same input through every branch and sum the results, each scaled by its mix gain.
    def _process(self, x, n):
        acc = self._acc[:, :n]
        acc[:] = 0.0
        for i, b in enumerate(self.branches):
            y = x
            for p in b:
                y = p.process(y)
            acc += self.params[f"mix{i}"].tick(n) * y
        return acc

    # Look up a pedal by name inside the branches.
    def find(self, name):
        for p in _walk([self]):
            if p is not self and p.name == name:
                return p
        return None


# Serialise a pedal (type, name, bypass, param values, branches) to a JSON-friendly dict.
def pedal_to_dict(p):
    d = {"type": type(p).__name__, "name": p.name, "bypass": p.bypass,
         "params": {k: v.value for k, v in p.params.items()}}
    if p.config():
        d["config"] = p.config()
    if isinstance(p, Parallel):
        d["branches"] = [[pedal_to_dict(q) for q in b] for b in p.branches]
        d["params"] = {k: v for k, v in d["params"].items()}
    return d


# Inverse of pedal_to_dict: look the class up in REGISTRY by its type name and rebuild it.
def pedal_from_dict(d):
    from . import pedals  # noqa: F401  (registers all pedal classes)
    cls = REGISTRY[d["type"]]
    if cls is Parallel:
        branches = [[pedal_from_dict(q) for q in b] for b in d["branches"]]
        p = Parallel(branches, mix=[d["params"][f"mix{i}"] for i in range(len(branches))], name=d["name"])
    else:
        p = cls(name=d["name"], **d.get("config", {}))
        for k, v in d.get("params", {}).items():
            p.set_param(k, v, _init=True)
    p.bypass = bool(d.get("bypass", False))
    return p


# A series chain of pedals. Pedal names must be unique so controls can address them by name.
class Board:
    def __init__(self, pedals, sr=44100, max_block=512, channels=1):
        self.pedals = list(pedals)
        names = [p.name for p in _walk(self.pedals)]
        if len(set(names)) != len(names):
            raise ValueError(f"pedal names must be unique, got {names}")
        # _old = frozen copy of the previous pedal order, alive only while cross-fading to a new order.
        self._old = None
        self._xf_pos = self._xf_total = 0
        self.prepare(sr, max_block, channels)

    # ---- lifecycle ------------------------------------------------------
    # (Re)allocate every pedal for this sample rate, block size and channel count.
    def prepare(self, sr, max_block, channels):
        self.sr, self.max_block, self.channels = int(sr), int(max_block), int(channels)
        ch = self.channels
        for p in self.pedals:
            p.prepare(self.sr, self.max_block, ch)
            ch = p.out_channels(ch)
        self._old = None
        return self

    def reset(self):
        self._old = None
        for p in self.pedals:
            p.reset()

    @property
    def out_channels(self):
        return _flow(self.pedals, self.channels)

    @property
    def names(self):
        return [p.name for p in self.pedals]

    # Search all pedals (including inside Parallel branches) by name.
    def find(self, name):
        for p in _walk(self.pedals):
            if p.name == name:
                return p
        raise KeyError(f"no pedal named {name!r}; have {[p.name for p in _walk(self.pedals)]}")

    # ---- control --------------------------------------------------------
    # Control API: all of these address a pedal by name; changes are smoothed or cross-faded by the pedal itself.
    def set_param(self, pedal, param, value):
        self.find(pedal).set_param(param, value)

    def set_bypass(self, pedal, flag):
        self.find(pedal).set_bypass(flag)

    # Re-route the chain without clicks: keep a deep copy of the old chain running and fade to the new one.
    def set_order(self, order, crossfade_ms=20.0):
        order = list(order)
        if sorted(order) != sorted(self.names):
            raise ValueError(f"order must be a permutation of {self.names}, got {order}")
        if order == self.names:
            return
        self._old = copy.deepcopy(self.pedals)          # shadow chain, old order, frozen state
        by = {p.name: p for p in self.pedals}
        self.pedals = [by[n] for n in order]
        self._xf_pos = 0
        self._xf_total = max(int(crossfade_ms * 1e-3 * self.sr), 1)

    # Apply a whole snapshot at once: params first, then bypass flags, then the order.
    def set_state(self, state, crossfade_ms=20.0):
        """state = {"order": [...], "params": {pedal: {param: v}}, "bypass": {pedal: bool}}"""
        for pn, ps in state.get("params", {}).items():
            for k, v in ps.items():
                self.set_param(pn, k, v)
        for pn, flag in state.get("bypass", {}).items():
            self.set_bypass(pn, flag)
        if "order" in state:
            self.set_order(state["order"], crossfade_ms)

    # Dispatch one automation event (used by render() and the live host).
    def apply_event(self, action):
        kind = action[0]
        if kind == "param":
            self.set_param(action[1], action[2], action[3])
        elif kind == "bypass":
            self.set_bypass(action[1], action[2])
        elif kind == "order":
            self.set_order(action[1], *(action[2:3]))
        elif kind == "state":
            self.set_state(action[1])
        else:
            raise ValueError(f"unknown event {action!r}")

    # ---- processing -----------------------------------------------------
    @staticmethod
    # Run x through each pedal in turn.
    def _chain(pedals, x):
        for p in pedals:
            x = p.process(x)
        return x

    # Accept any length: short input is one block, long input is split into max_block chunks.
    def process(self, x):
        x = np.asarray(x)
        if x.dtype != np.float64:
            x = x.astype(np.float64)
        if x.ndim == 1:
            x = x[None, :]
        n = x.shape[1]
        if n <= self.max_block:
            return self._block(x)
        out = None
        for s in range(0, n, self.max_block):
            y = self._block(x[:, s:s + self.max_block])
            if out is None:
                out = np.empty((y.shape[0], n))
            out[:, s:s + y.shape[1]] = y
        return out

    # Process one block. While re-ordering, run both chains and blend them.
    def _block(self, x):
        y = self._chain(self.pedals, x)
        if self._old is None:
            return y
        yo = self._chain(self._old, x)
        n = x.shape[1]
        rows = max(y.shape[0], yo.shape[0])
        if y.shape[0] < rows:
            y = np.broadcast_to(y[:1], (rows, n))
        if yo.shape[0] < rows:
            yo = np.broadcast_to(yo[:1], (rows, n))
        # pos ramps 0 -> 1 across the cross-fade.
        pos = np.minimum((self._xf_pos + np.arange(1, n + 1)) / self._xf_total, 1.0)
        # Equal-power blend (cos/sin) keeps loudness constant during the fade.
        out = yo * np.cos(0.5 * np.pi * pos) + y * np.sin(0.5 * np.pi * pos)
        self._xf_pos += n
        if self._xf_pos >= self._xf_total:
            self._old = None
        return out

    # ---- presets --------------------------------------------------------
    # Presets are plain JSON: a version number plus the list of pedal dicts.
    def to_dict(self):
        return {"version": 1, "pedals": [pedal_to_dict(p) for p in self.pedals]}

    @classmethod
    def from_dict(cls, d, sr=44100, max_block=512, channels=1):
        return cls([pedal_from_dict(p) for p in d["pedals"]], sr=sr, max_block=max_block, channels=channels)

    def save(self, path):
        with open(path, "w") as f:
            json.dump(self.to_dict(), f, indent=2)

    @classmethod
    def load(cls, path, **kw):
        with open(path) as f:
            return cls.from_dict(json.load(f), **kw)
