"""[AI] Pedalboard graph: Series chains and Parallel split/mix nodes.

Any node is just "something with process(block) -> block", so nodes nest:
    Series([gate, Parallel([dry_path, Series([od, eq])], mix=[0.5, 0.5]), cab])
Reordering = reordering the list; no effect code changes.
"""
import time
import numpy as np
from .effect import Effect


class Series(Effect):
    def __init__(self, nodes, sr=48000):
        super().__init__(sr)
        self.nodes = list(nodes)

    def _process(self, x):
        for n in self.nodes:
            t0 = time.perf_counter()
            x = n.process(x)
            n.last_ms = (time.perf_counter() - t0) * 1e3  # per-node CPU profile
        return x

    def profile(self):
        return {type(n).__name__ + f"[{i}]": n.last_ms for i, n in enumerate(self.nodes)}


class Parallel(Effect):
    """Split input to each branch, mix with static gains."""

    def __init__(self, branches, mix=None, sr=48000):
        super().__init__(sr)
        self.branches = list(branches)
        self.mix = mix or [1.0 / len(branches)] * len(branches)

    def _process(self, x):
        return sum(g * b.process(x) for g, b in zip(self.mix, self.branches))
