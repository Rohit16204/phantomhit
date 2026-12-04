"""Chained block hashing, the way vLLM / SGLang identify prefix-cache blocks.

A prompt is cut into fixed-size token blocks. Each block's id is
hash(parent_id, block_tokens), so two prompts share a block id iff they share
the *entire* prefix up to and including that block. Only full blocks are
cacheable; a trailing partial block is never cached.
"""

from __future__ import annotations

from collections.abc import Sequence

ROOT_HASH = 0x9E3779B97F4A7C15  # arbitrary non-zero root, golden-ratio constant


def block_hashes(tokens: Sequence[int], block_size: int = 16, parent: int = ROOT_HASH) -> list[int]:
    """Return the chained hash of every *full* block in ``tokens``.

    Python's ``hash`` on tuples of ints is deterministic across processes
    (PYTHONHASHSEED only affects str/bytes), so results are reproducible.
    """
    if block_size <= 0:
        raise ValueError("block_size must be positive")
    out: list[int] = []
    h = parent
    n_full = len(tokens) // block_size
    for i in range(n_full):
        h = hash((h, tuple(tokens[i * block_size : (i + 1) * block_size])))
        out.append(h)
    return out
