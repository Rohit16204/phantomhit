"""An LRU prefix cache over chained block hashes.

Eviction order mirrors vLLM's free-block queue: when a request's blocks are
released they are appended tail-first, so the *prefix* of a sequence is the
most recently used part and the tail is evicted first. That keeps shared
system prompts alive longest, which is what real engines do.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence


class LRUBlockCache:
    """Fixed-capacity set of block hashes with LRU eviction."""

    __slots__ = ("capacity", "_d", "evictions")

    def __init__(self, capacity: int) -> None:
        if capacity < 0:
            raise ValueError("capacity must be >= 0")
        self.capacity = int(capacity)
        self._d: OrderedDict[int, None] = OrderedDict()
        self.evictions = 0

    def __len__(self) -> int:
        return len(self._d)

    def __contains__(self, h: object) -> bool:
        return h in self._d

    def match(self, hashes: Sequence[int]) -> int:
        """Number of leading blocks of ``hashes`` that are cached."""
        d = self._d
        n = 0
        for h in hashes:
            if h in d:
                n += 1
            else:
                break
        return n

    def touch(self, hashes: Sequence[int]) -> None:
        """Mark cached blocks as most-recently-used, prefix ending up newest."""
        d = self._d
        for h in reversed(hashes):
            if h in d:
                d.move_to_end(h)

    def insert(self, hashes: Sequence[int]) -> int:
        """Insert/refresh blocks tail-first, then evict down to capacity.

        Returns the number of blocks evicted.
        """
        d = self._d
        for h in reversed(hashes):
            if h in d:
                d.move_to_end(h)
            else:
                d[h] = None
        return self.shrink_to(self.capacity)

    def shrink_to(self, size: int) -> int:
        """Evict least-recently-used blocks until at most ``size`` remain."""
        d = self._d
        size = max(0, size)
        n = 0
        while len(d) > size:
            d.popitem(last=False)
            n += 1
        self.evictions += n
        return n

    def remove(self, hashes: Sequence[int]) -> None:
        for h in hashes:
            self._d.pop(h, None)

    def clear(self) -> None:
        self._d.clear()
