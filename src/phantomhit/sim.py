"""Discrete-event simulator: router replicas -> workers with real LRU KV caches.

Worker model (one per GPU/engine replica):
  * FIFO queue, one request in service at a time (a throughput-equivalent
    abstraction of a continuously batched engine).
  * Service time = overhead + t_prefill * uncached_prompt_tokens
                   + t_decode * output_tokens.
  * At service start the engine looks up the longest cached prefix, pins it,
    and evicts LRU blocks to make room for the new blocks it will write.
  * At completion all prompt+output blocks become cached (tail evicted first).
  * Optional perturbations that real engines have and routers don't see:
    - restarts (cache flush), Poisson per worker;
    - capacity jitter: usable KV pool shrinks/grows as other memory demands
      (batch size, LoRA, CUDA graphs) change, redrawn every jitter period.

Router model:
  * R router replicas; each request lands on a uniformly random replica
    (L4 load balancer in front). Each replica owns its own predictor state.
  * Load signal is shared and accurate (as if scraped from engine metrics), so
    the only thing that differs between policies is the cache belief.
  * cost(w) = queued_work(w) + t_prefill * predicted_uncached_tokens(w);
    pick argmin, ties broken by lower load, then at random.
"""

from __future__ import annotations

import heapq
import itertools
from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .blocks import block_hashes
from .cache import LRUBlockCache
from .predictors import (
    FeedbackLedger,
    FeedbackShadow,
    GlobalLRULedger,
    Ledger,
    Oracle,
    ShadowLRU,
    TTLLedger,
)
from .request import Request
from .workload import Workload, WorkloadConfig

POLICIES = (
    "round_robin",
    "least_work",
    "ledger",
    "ledger_ttl",
    "ledger_glru",
    "ledger_fb",
    "shadow",
    "shadow_sampled",
    "shadow_fb",
    "oracle",
    "chbl",
)

ARRIVAL, COMPLETE, RESTART, JITTER, SESSION = range(5)


@dataclass
class SimConfig:
    policy: str = "shadow_fb"
    n_workers: int = 8
    capacity_blocks: int = 2048  # per worker, 16-token blocks -> 32k tokens
    block_size: int = 16
    t_overhead: float = 0.010
    t_prefill: float = 0.0001  # s per uncached prompt token (~10k tok/s)
    t_decode: float = 0.0005  # s per output token, throughput-equivalent
    n_replicas: int = 1
    restart_mean_s: float | None = None
    cap_jitter: float = 0.0  # usable pool varies in [C*(1-jitter), C]
    jitter_period_s: float = 20.0
    shadow_capacity_scale: float = 1.0  # router's capacity estimate / truth
    ttl_s: float = 120.0
    chbl_eps: float = 0.25  # bounded-load slack: accept load <= (1+eps)*mean
    chbl_key_blocks: int = 64  # prefix depth (blocks) hashed into the CH key
    glru_entries: int | None = None  # default: total cluster capacity
    warmup_frac: float = 0.15
    seed: int = 0
    workload: WorkloadConfig = field(default_factory=WorkloadConfig)


class Worker:
    __slots__ = ("wid", "cache", "nominal", "queue", "running", "busy", "load", "reserved", "restarts")

    def __init__(self, wid: int, capacity: int) -> None:
        self.wid = wid
        self.cache = LRUBlockCache(capacity)
        self.nominal = capacity
        self.queue: deque[Request] = deque()
        self.running: Request | None = None
        self.busy = 0.0
        self.load = 0.0  # router-visible outstanding work estimate (s)
        self.reserved = 0  # blocks held by the running request outside the cache
        self.restarts = 0


def _make_predictor(cfg: SimConfig, workers: list[Worker]):
    n = cfg.n_workers
    shadow_cap = max(1, int(cfg.capacity_blocks * cfg.shadow_capacity_scale))
    p = cfg.policy
    if p == "oracle":
        return Oracle(workers)
    if p == "ledger":
        return Ledger(n)
    if p == "ledger_fb":
        return FeedbackLedger(n)
    if p == "ledger_ttl":
        return TTLLedger(n, cfg.ttl_s)
    if p == "ledger_glru":
        return GlobalLRULedger(n, cfg.glru_entries or cfg.capacity_blocks * n)
    sampled_cap = max(1, shadow_cap // cfg.n_replicas)
    if p == "shadow":
        return ShadowLRU(n, shadow_cap)
    if p == "shadow_sampled":
        return ShadowLRU(n, sampled_cap)
    if p == "shadow_fb":
        return FeedbackShadow(n, sampled_cap)
    if p in ("round_robin", "least_work", "chbl"):
        return None
    raise ValueError(f"unknown policy {p!r}; choose from {POLICIES}")


class Simulator:
    def __init__(self, cfg: SimConfig) -> None:
        self.cfg = cfg
        self.rng = np.random.default_rng((cfg.seed, 1))
        self.wl = Workload(cfg.workload, seed=cfg.seed)
        self.workers = [Worker(i, cfg.capacity_blocks) for i in range(cfg.n_workers)]
        self.preds = [_make_predictor(cfg, self.workers) for _ in range(cfg.n_replicas)]
        self.events: list[tuple[float, int, int, object]] = []
        self._seq = itertools.count()
        self._rid = itertools.count()
        self._rr = 0
        self.done: list[Request] = []
        self.mean_out = 200.0  # router's running estimate of output length
        self.now = 0.0

    # ---- event plumbing -------------------------------------------------
    def _push(self, t: float, kind: int, payload: object) -> None:
        heapq.heappush(self.events, (t, next(self._seq), kind, payload))

    def run(self) -> list[Request]:
        cfg = self.cfg
        for s in self.wl.sessions:
            self._push(s.start, SESSION, s)
        horizon = cfg.workload.duration_s
        if cfg.restart_mean_s:
            for w in self.workers:
                self._push(self.rng.exponential(cfg.restart_mean_s), RESTART, w)
        if cfg.cap_jitter > 0:
            for w in self.workers:
                self._push(self.rng.uniform(0, cfg.jitter_period_s), JITTER, w)
        while self.events:
            t, _, kind, payload = heapq.heappop(self.events)
            self.now = t
            if kind == SESSION:
                self._next_turn(payload, t)
            elif kind == ARRIVAL:
                self._arrive(payload, t)
            elif kind == COMPLETE:
                self._complete(payload, t)
            elif kind == RESTART:
                w = payload
                w.cache.clear()
                w.restarts += 1
                if t < horizon:
                    self._push(t + self.rng.exponential(cfg.restart_mean_s), RESTART, w)
            elif kind == JITTER:
                w = payload
                w.cache.capacity = int(w.nominal * (1 - self.rng.uniform(0, cfg.cap_jitter)))
                w.cache.shrink_to(w.cache.capacity - w.reserved)
                if t < horizon:
                    self._push(t + cfg.jitter_period_s, JITTER, w)
        return self.done

    # ---- workload ---------------------------------------------------------
    def _next_turn(self, s, t: float) -> None:
        k = s.next_turn
        if k >= len(s.turns):
            return
        user, out_len = s.turns[k]
        if k == 0:
            s.history = list(self.wl.system_prompts[s.system_id])
        s.history.extend(user)
        if len(s.history) + out_len > self.cfg.workload.max_context:
            return
        out_tokens = self.wl.output_tokens(s, k, out_len)
        full = block_hashes(s.history + out_tokens, self.cfg.block_size)
        n_prompt_blocks = len(s.history) // self.cfg.block_size
        req = Request(
            rid=next(self._rid),
            sid=s.sid,
            turn=k,
            arrival=t,
            prompt_len=len(s.history),
            output_len=out_len,
            prompt_hashes=full[:n_prompt_blocks],
            full_hashes=full,
        )
        s.history.extend(out_tokens)
        s.next_turn += 1
        self._push(t, ARRIVAL, req)

    # ---- routing ----------------------------------------------------------
    def _arrive(self, req: Request, t: float) -> None:
        cfg = self.cfg
        req.replica = int(self.rng.integers(cfg.n_replicas))
        pred = self.preds[req.replica]
        B = cfg.block_size
        if cfg.policy == "round_robin":
            wid, p = self._rr % cfg.n_workers, 0
            self._rr += 1
        elif cfg.policy == "chbl":
            wid, p = self._chbl(req), 0
        else:
            best = None
            jitter = self.rng.random(cfg.n_workers)  # random tie-break
            for w in self.workers:
                pb = pred.predict(w.wid, req.prompt_hashes, t) if pred else 0
                cost = w.load + cfg.t_prefill * (req.prompt_len - pb * B)
                key = (cost, w.load, jitter[w.wid])
                if best is None or key < best[0]:
                    best = (key, w.wid, pb)
            _, wid, p = best
        req.worker, req.pred_blocks = wid, p
        req.est_service = (
            cfg.t_overhead + cfg.t_prefill * (req.prompt_len - p * B) + cfg.t_decode * self.mean_out
        )
        if pred:
            pred.on_route(wid, req, t)
        w = self.workers[wid]
        w.load += req.est_service
        w.queue.append(req)
        if w.running is None:
            self._start(w, t)

    def _chbl(self, req: Request) -> int:
        """Rendezvous hashing with bounded loads on a prefix key.

        Stateless, so every router replica makes the same choice for the same
        prefix without any synchronisation (Mirrokni et al., SODA'18).
        """
        cfg = self.cfg
        hs = req.prompt_hashes
        key = hs[min(len(hs), cfg.chbl_key_blocks) - 1] if hs else req.sid
        ranked = sorted(self.workers, key=lambda w: hash((key, w.wid)), reverse=True)
        mean = sum(w.load for w in self.workers) / cfg.n_workers
        bound = (1 + cfg.chbl_eps) * mean + cfg.t_overhead
        for w in ranked:
            if w.load <= bound:
                return w.wid
        return min(self.workers, key=lambda w: w.load).wid

    # ---- engine -----------------------------------------------------------
    def _start(self, w: Worker, t: float) -> None:
        cfg = self.cfg
        req = w.queue.popleft()
        w.running = req
        k = w.cache.match(req.prompt_hashes)
        w.cache.touch(req.prompt_hashes[:k])
        new_blocks = len(req.full_hashes) - k
        w.reserved = new_blocks
        # make room for the blocks this request will write; matched prefix is MRU
        w.cache.shrink_to(max(k, w.cache.capacity - new_blocks))
        req.true_blocks = k
        req.start = t
        prefill = cfg.t_overhead + cfg.t_prefill * (req.prompt_len - k * cfg.block_size)
        req.first_token = t + prefill
        service = prefill + cfg.t_decode * req.output_len
        w.busy += service
        self._push(t + service, COMPLETE, w)

    def _complete(self, w: Worker, t: float) -> None:
        req = w.running
        assert req is not None
        req.finish = t
        w.reserved = 0
        w.cache.insert(req.full_hashes)
        w.load = max(0.0, w.load - req.est_service)
        w.running = None
        self.mean_out += 0.01 * (req.output_len - self.mean_out)
        pred = self.preds[req.replica]
        if pred:
            pred.on_complete(w.wid, req, t)
        self.done.append(req)
        s = self.wl.sessions[req.sid]
        if s.next_turn < len(s.turns):
            self._push(t + s.think[req.turn], SESSION, s)
        if w.queue:
            self._start(w, t)


def summarize(cfg: SimConfig, done: list[Request], workers: list[Worker] | None = None) -> dict:
    B = cfg.block_size
    t0 = cfg.warmup_frac * cfg.workload.duration_s
    reqs = [r for r in done if r.arrival >= t0 and r.arrival < cfg.workload.duration_s]
    if not reqs:
        raise RuntimeError("no requests after warmup; increase duration or rate")
    prompt = sum(r.prompt_len for r in reqs)
    true_hit = sum(r.true_blocks for r in reqs) * B
    pred_hit = sum(r.pred_blocks for r in reqs) * B
    phantom = sum(max(0, r.pred_blocks - r.true_blocks) for r in reqs) * B
    missed = sum(max(0, r.true_blocks - r.pred_blocks) for r in reqs) * B
    ttft = np.array([r.first_token - r.arrival for r in reqs]) * 1000
    out = {
        "policy": cfg.policy,
        "requests": len(reqs),
        "hit_rate": true_hit / prompt,
        "phantom_rate": phantom / pred_hit if pred_hit else 0.0,
        "missed_rate": missed / true_hit if true_hit else 0.0,
        "prefill_tok_per_req": (prompt - true_hit) / len(reqs),
        "ttft_mean_ms": float(ttft.mean()),
        "ttft_p50_ms": float(np.percentile(ttft, 50)),
        "ttft_p99_ms": float(np.percentile(ttft, 99)),
    }
    if workers:
        busy = np.array([w.busy for w in workers])
        out["imbalance"] = float(busy.max() / busy.mean()) if busy.mean() else 1.0
        out["utilization"] = float(busy.sum() / (len(workers) * cfg.workload.duration_s))
    return out


def simulate(cfg: SimConfig) -> dict:
    sim = Simulator(cfg)
    done = sim.run()
    return summarize(cfg, done, sim.workers)
