"""Synthetic multi-turn chat workload with shared system prompts.

The shape follows what the prefix-caching literature reports for production
chat/agent traffic: a small set of popular system prompts (Zipf popularity),
multi-turn sessions that resend the whole history every turn, an optional
long unique document on the first turn (RAG-style), and think time between
turns. Sessions are closed-loop: turn k+1 arrives only after turn k finishes.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

VOCAB = 32_000


@dataclass
class WorkloadConfig:
    session_rate: float = 1.0  # new sessions per second (Poisson)
    duration_s: float = 1200.0  # sessions start in [0, duration)
    n_system_prompts: int = 24
    system_len: tuple[int, int] = (256, 2048)
    zipf_a: float = 1.1
    doc_prob: float = 0.35
    doc_len: tuple[int, int] = (800, 3000)
    mean_turns: float = 5.0
    user_len: tuple[int, int] = (20, 200)
    output_lognorm: tuple[float, float] = (5.3, 0.6)  # median ~200 tokens
    max_output: int = 1024
    think_mean_s: float = 15.0
    max_context: int = 8192


@dataclass
class Session:
    sid: int
    start: float
    system_id: int
    turns: list[tuple[list[int], int]]  # (user tokens, output length)
    think: list[float]
    rng_seed: int
    history: list[int] = field(default_factory=list)
    next_turn: int = 0


class Workload:
    def __init__(self, cfg: WorkloadConfig, seed: int = 0) -> None:
        self.cfg = cfg
        rng = np.random.default_rng(seed)
        lo, hi = cfg.system_len
        self.system_prompts: list[list[int]] = [
            rng.integers(0, VOCAB, int(rng.integers(lo, hi + 1))).tolist()
            for _ in range(cfg.n_system_prompts)
        ]
        ranks = np.arange(1, cfg.n_system_prompts + 1, dtype=float)
        p = ranks ** (-cfg.zipf_a)
        self.system_p = p / p.sum()
        self.sessions: list[Session] = []
        t = 0.0
        sid = 0
        while True:
            t += rng.exponential(1.0 / cfg.session_rate)
            if t >= cfg.duration_s:
                break
            self.sessions.append(self._make_session(sid, t, rng))
            sid += 1

    def _make_session(self, sid: int, start: float, rng: np.random.Generator) -> Session:
        cfg = self.cfg
        system_id = int(rng.choice(cfg.n_system_prompts, p=self.system_p))
        n_turns = int(rng.geometric(1.0 / cfg.mean_turns))
        turns: list[tuple[list[int], int]] = []
        for k in range(n_turns):
            ulen = int(rng.integers(cfg.user_len[0], cfg.user_len[1] + 1))
            if k == 0 and rng.random() < cfg.doc_prob:
                ulen += int(rng.integers(cfg.doc_len[0], cfg.doc_len[1] + 1))
            user = rng.integers(0, VOCAB, ulen).tolist()
            out = int(min(cfg.max_output, max(1, rng.lognormal(*cfg.output_lognorm))))
            turns.append((user, out))
        think = rng.exponential(cfg.think_mean_s, n_turns).tolist()
        return Session(sid, start, system_id, turns, think, int(rng.integers(2**31)))

    def output_tokens(self, session: Session, turn: int, n: int) -> list[int]:
        """Deterministic 'model output' for a turn (what the engine would generate)."""
        rng = np.random.default_rng((session.rng_seed, turn))
        return rng.integers(0, VOCAB, n).tolist()
