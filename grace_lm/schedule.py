"""Content-independent KV access. One row per layer and KV head."""

import ctypes as ct
import random
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

POLICIES = ("dense", "recent", "static", "random", "rotate")


@dataclass(frozen=True)
class Access:
    policy: str
    prefix: int = 512
    window: int = 64
    budget: int = 32

    def __post_init__(self):
        if self.policy not in POLICIES or min(self.prefix, self.window) < 1:
            raise ValueError("Invalid policy, prefix or window")
        if (
            self.policy not in ("dense", "recent")
            and not 1 <= self.budget <= self.prefix
        ):
            raise ValueError("Remote budget must be in [1, prefix]")

    def pool(self, t):
        """Exclusive upper bound of the remote range at a sparse position."""
        return max(self.prefix, t + 1 - self.window)

    def row(self, length, seed):
        """Transparent reference, with independent random state per row."""
        rng = random.Random(seed)
        remaining = []
        fixed = None
        for t in range(self.prefix, length):
            n = self.pool(t)
            if self.policy == "recent":
                yield []
                continue
            if self.policy == "dense":
                yield list(range(n))
                continue
            if self.policy == "static" and fixed is not None:
                yield fixed.copy()
                continue
            if self.policy == "rotate":
                if remaining and t - self.window >= self.prefix:
                    remaining.append(t - self.window)
                if len(remaining) < self.budget:
                    pick = remaining[::-1]
                    remaining = list(range(n))
                else:
                    pick = []
                # When a query straddles two cycles, do not repeat or charge
                # the old tail to the new one.
                excluded = set(pick)
                while len(pick) < self.budget:
                    i = rng.randrange(len(remaining))
                    if remaining[i] in excluded:
                        continue
                    pick.append(remaining[i])
                    remaining[i] = remaining[-1]
                    remaining.pop()
            else:
                if fixed is None:
                    remaining = list(range(n))
                    pick = []
                    for _ in range(self.budget):
                        i = rng.randrange(len(remaining))
                        pick.append(remaining[i])
                        remaining[i] = remaining[-1]
                        remaining.pop()
                    fixed = pick.copy()
                else:
                    pick = rng.sample(range(n), self.budget)
            yield pick

    def indices(self, length, layers, heads, seed, native=None):
        """Return int16 [sparse positions, layers, KV heads, remote slots]."""
        if min(layers, heads, length) < 1 or length > 32768 or not 0 <= seed < 2**64:
            raise ValueError("Invalid schedule shape or seed")
        if self.policy == "dense" or length <= self.prefix:
            return None
        slots = 0 if self.policy == "recent" else self.budget
        out = np.empty((length - self.prefix, layers, heads, slots), dtype=np.int16)
        if not slots:
            return out
        if native:
            status = _function(str(Path(native).resolve()))(
                length,
                self.prefix,
                self.window,
                slots,
                layers * heads,
                seed,
                out.ctypes.data,
                {"rotate": 0, "random": 1, "static": 2}[self.policy],
            )
            if status:
                raise ValueError("C++ sampler rejected the requested dimensions")
        else:
            for j in range(layers * heads):
                out[:, j // heads, j % heads] = list(self.row(length, seed + (j << 64)))
        return out


@lru_cache
def _function(path):
    lib = ct.CDLL(path)
    fn = lib.grace_schedule
    fn.restype = ct.c_int
    fn.argtypes = [ct.c_int] * 5 + [ct.c_uint64, ct.c_void_p, ct.c_int]
    return fn


if __name__ == "__main__":
    for policy in ("static", "random", "rotate"):
        a = Access(policy, 12, 4, 3)
        rows = list(a.row(16, 42))
        print(f"{policy:7s}  {rows}   {len(set().union(*rows))}/12 positions visited")
