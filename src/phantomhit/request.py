from __future__ import annotations

from dataclasses import dataclass


@dataclass(slots=True)
class Request:
    rid: int
    sid: int
    turn: int
    arrival: float
    prompt_len: int  # tokens
    output_len: int  # tokens
    prompt_hashes: list[int]  # full prompt blocks
    full_hashes: list[int]  # blocks of prompt + output (what the engine caches)
    replica: int = -1
    worker: int = -1
    pred_blocks: int = 0  # router's belief at routing time, on the chosen worker
    true_blocks: int = 0  # actually reused at service start ("usage.cached_tokens")
    est_service: float = 0.0
    start: float = -1.0
    first_token: float = -1.0
    finish: float = -1.0
