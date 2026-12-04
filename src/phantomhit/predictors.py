"""What a router *believes* each worker has cached.

Every cache-aware router keeps some model of per-worker cache contents. They
differ in what they learn from and how they forget:

  oracle      reads the true caches (precise mode with instant KV events)
  ledger      remembers every prefix it routed, never forgets
              (approximate mode with no eviction / huge tree cap)
  ledger_ttl  forgets entries older than a TTL (Dynamo --no-kv-events, 120 s)
  ledger_glru one global LRU over all workers' entries with a size cap
              (SGLang-style max_tree_size pruning)
  shadow      per-worker LRU sized to the worker's KV capacity, fed with the
              full prompt+output of each completed request
  shadow_sampled
              shadow, but with R router replicas each replica sees only ~1/R
              of the insertions, so it simulates a cache of C/R blocks
              (the SHARDS sampling argument, Waldspurger et al., FAST'15)
  shadow_fb   shadow_sampled + feedback from usage.cached_tokens on each
              response: online capacity calibration and flush-on-restart
              detection

Only `oracle` needs engine cooperation (KV events). Everything else uses
information any HTTP proxy already sees.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from .cache import LRUBlockCache
from .request import Request

if TYPE_CHECKING:
    from .sim import Worker


class Predictor(Protocol):
    name: str

    def predict(self, wid: int, hashes: Sequence[int], t: float) -> int: ...
    def on_route(self, wid: int, req: Request, t: float) -> None: ...
    def on_complete(self, wid: int, req: Request, t: float) -> None: ...


class Oracle:
    name = "oracle"

    def __init__(self, workers: list[Worker]) -> None:
        self.workers = workers

    def predict(self, wid: int, hashes: Sequence[int], t: float) -> int:
        return self.workers[wid].cache.match(hashes)

    def on_route(self, wid: int, req: Request, t: float) -> None:
        pass

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        pass


class Ledger:
    name = "ledger"

    def __init__(self, n_workers: int) -> None:
        self.sets: list[set[int]] = [set() for _ in range(n_workers)]

    def predict(self, wid: int, hashes: Sequence[int], t: float) -> int:
        s = self.sets[wid]
        n = 0
        for h in hashes:
            if h in s:
                n += 1
            else:
                break
        return n

    def on_route(self, wid: int, req: Request, t: float) -> None:
        self.sets[wid].update(req.prompt_hashes)

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        pass

    def flush(self, wid: int) -> None:
        self.sets[wid].clear()


class TTLLedger:
    name = "ledger_ttl"

    def __init__(self, n_workers: int, ttl_s: float = 120.0) -> None:
        self.ttl = ttl_s
        self.maps: list[dict[int, float]] = [{} for _ in range(n_workers)]

    def predict(self, wid: int, hashes: Sequence[int], t: float) -> int:
        m = self.maps[wid]
        cutoff = t - self.ttl
        n = 0
        for h in hashes:
            ts = m.get(h)
            if ts is not None and ts >= cutoff:
                n += 1
            else:
                break
        return n

    def on_route(self, wid: int, req: Request, t: float) -> None:
        m = self.maps[wid]
        for h in req.prompt_hashes:
            m[h] = t

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        pass

    def flush(self, wid: int) -> None:
        self.maps[wid].clear()


class GlobalLRULedger:
    name = "ledger_glru"

    def __init__(self, n_workers: int, max_entries: int) -> None:
        self.max_entries = max_entries
        self.lru: OrderedDict[tuple[int, int], None] = OrderedDict()

    def predict(self, wid: int, hashes: Sequence[int], t: float) -> int:
        d = self.lru
        n = 0
        for h in hashes:
            if (wid, h) in d:
                n += 1
            else:
                break
        return n

    def on_route(self, wid: int, req: Request, t: float) -> None:
        d = self.lru
        for h in reversed(req.prompt_hashes):
            k = (wid, h)
            if k in d:
                d.move_to_end(k)
            else:
                d[k] = None
        while len(d) > self.max_entries:
            d.popitem(last=False)

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        pass

    def flush(self, wid: int) -> None:
        for k in [k for k in self.lru if k[0] == wid]:
            del self.lru[k]


class ShadowLRU:
    """Per-worker LRU mirror sized to the worker's (estimated) KV capacity."""

    name = "shadow"

    def __init__(self, n_workers: int, capacity_blocks: int) -> None:
        self.caches = [LRUBlockCache(capacity_blocks) for _ in range(n_workers)]

    def predict(self, wid: int, hashes: Sequence[int], t: float) -> int:
        return self.caches[wid].match(hashes)

    def on_route(self, wid: int, req: Request, t: float) -> None:
        pass

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        self.caches[wid].insert(req.full_hashes)

    def flush(self, wid: int) -> None:
        self.caches[wid].clear()


class FeedbackShadow(ShadowLRU):
    """ShadowLRU that corrects itself from each response's cached-token count.

    Every OpenAI-compatible engine (vLLM, SGLang) can report
    ``usage.prompt_tokens_details.cached_tokens``. Comparing it with what the
    shadow predicted for the same request gives a free error signal:

    * predicted > actual (a *phantom hit*): the worker holds less than the
      shadow thinks -> shrink this worker's capacity estimate (multiplicative
      decrease) and drop the phantom blocks.
    * predicted < actual (a *missed hit*): the worker holds more -> grow the
      estimate (additive increase).
    * actual == 0 although a long prefix was predicted: the worker almost
      certainly restarted or flushed -> clear the shadow for that worker.
    """

    name = "shadow_fb"

    def __init__(
        self,
        n_workers: int,
        capacity_blocks: int,
        md: float = 0.97,
        ai_blocks: int = 8,
        flush_min_blocks: int = 8,
        min_capacity: int = 16,
    ) -> None:
        super().__init__(n_workers, capacity_blocks)
        self.md = md
        self.ai = ai_blocks
        self.flush_min = flush_min_blocks
        self.min_cap = min_capacity
        self.max_cap = capacity_blocks * 4
        self.flushes = 0

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        cache = self.caches[wid]
        p, k = req.pred_blocks, req.true_blocks
        if k == 0 and p >= self.flush_min:
            cache.clear()
            self.flushes += 1
        elif p > k:
            cache.remove(req.prompt_hashes[k:p])
            cache.capacity = max(self.min_cap, int(cache.capacity * self.md))
        elif k > p:
            cache.capacity = min(self.max_cap, cache.capacity + self.ai)
        cache.insert(req.full_hashes)


class FeedbackLedger(Ledger):
    """Ledger plus the cheapest feedback rule: flush on an unexpected zero."""

    name = "ledger_fb"

    def __init__(self, n_workers: int, flush_min_blocks: int = 8) -> None:
        super().__init__(n_workers)
        self.flush_min = flush_min_blocks

    def on_complete(self, wid: int, req: Request, t: float) -> None:
        if req.true_blocks == 0 and req.pred_blocks >= self.flush_min:
            self.flush(wid)
            self.sets[wid].update(req.prompt_hashes)
