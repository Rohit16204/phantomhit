from collections import OrderedDict

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from phantomhit.blocks import block_hashes
from phantomhit.cache import LRUBlockCache
from phantomhit.predictors import FeedbackShadow, GlobalLRULedger, Ledger, TTLLedger
from phantomhit.request import Request

tokens = st.lists(st.integers(0, 50), max_size=120)


# ---------------------------------------------------------------- block hashing
@given(tokens, tokens)
def test_shared_blocks_iff_shared_prefix(a, b):
    ha, hb = block_hashes(a, 4), block_hashes(b, 4)
    for i in range(min(len(ha), len(hb))):
        same_prefix = a[: 4 * (i + 1)] == b[: 4 * (i + 1)]
        assert (ha[i] == hb[i]) == same_prefix


@given(tokens, st.integers(1, 9))
def test_only_full_blocks_and_prefix_stable(a, bs):
    h = block_hashes(a, bs)
    assert len(h) == len(a) // bs
    # appending tokens never changes existing block ids
    assert block_hashes(a + [1, 2, 3, 4, 5, 6, 7, 8, 9], bs)[: len(h)] == h


def test_block_size_validation():
    with pytest.raises(ValueError):
        block_hashes([1, 2], 0)


# ---------------------------------------------------------------- LRU cache
class RefLRU:
    """Obviously-correct reference model."""

    def __init__(self, cap):
        self.cap, self.d = cap, OrderedDict()

    def insert(self, hs):
        for h in reversed(hs):
            self.d.pop(h, None)
            self.d[h] = None
        while len(self.d) > self.cap:
            self.d.popitem(last=False)


ops = st.lists(st.lists(st.integers(0, 30), max_size=12), max_size=40)


@settings(max_examples=200)
@given(st.integers(0, 20), ops)
def test_lru_matches_reference_model(cap, seqs):
    c, ref = LRUBlockCache(cap), RefLRU(cap)
    for s in seqs:
        c.insert(s)
        ref.insert(s)
        assert list(c._d) == list(ref.d)
        assert len(c) <= cap


@given(st.integers(1, 50), st.lists(st.integers(), min_size=1, max_size=80, unique=True))
def test_prefix_survives_longest(cap, seq):
    c = LRUBlockCache(cap)
    c.insert(seq)
    # tail-first eviction: what remains is exactly the leading min(cap, len) blocks
    assert c.match(seq) == min(cap, len(seq))


def test_match_stops_at_first_gap():
    c = LRUBlockCache(10)
    c.insert([1, 2, 3])
    c.remove([2])
    assert c.match([1, 2, 3]) == 1


def test_shrink_and_clear():
    c = LRUBlockCache(10)
    c.insert(list(range(10)))
    assert c.shrink_to(4) == 6 and len(c) == 4 and c.match(list(range(10))) == 4
    c.clear()
    assert len(c) == 0


# ---------------------------------------------------------------- predictors
def req(prompt, full=None, pred=0, true=0):
    return Request(
        0,
        0,
        0,
        0.0,
        len(prompt) * 16,
        1,
        list(prompt),
        list(full or prompt),
        pred_blocks=pred,
        true_blocks=true,
    )


def test_ledger_never_forgets():
    p = Ledger(2)
    p.on_route(0, req([1, 2, 3]), 0.0)
    assert p.predict(0, [1, 2, 3, 4], 1e9) == 3
    assert p.predict(1, [1, 2, 3], 0.0) == 0


def test_ttl_ledger_expires():
    p = TTLLedger(1, ttl_s=10)
    p.on_route(0, req([1, 2]), 0.0)
    assert p.predict(0, [1, 2], 10.0) == 2
    assert p.predict(0, [1, 2], 10.01) == 0


def test_global_lru_cap():
    p = GlobalLRULedger(2, max_entries=3)
    p.on_route(0, req([1, 2]), 0.0)
    p.on_route(1, req([7, 8]), 0.0)
    assert len(p.lru) == 3
    assert p.predict(1, [7, 8], 0.0) == 2
    assert p.predict(0, [1, 2], 0.0) == 1  # tail of the older sequence evicted


def test_feedback_shadow_rules():
    p = FeedbackShadow(1, capacity_blocks=100, md=0.5, ai_blocks=10, flush_min_blocks=4)
    p.on_complete(0, req([1, 2, 3, 4, 5]), 0.0)
    assert p.predict(0, [1, 2, 3, 4, 5], 0.0) == 5
    # phantom: predicted 5, got 2 -> capacity halves
    p.on_complete(0, req([9], pred=5, true=2), 0.0)
    assert p.caches[0].capacity == 50
    # missed: predicted 0, got 3 -> additive increase
    p.on_complete(0, req([9], pred=0, true=3), 0.0)
    assert p.caches[0].capacity == 60
    # unexpected zero -> flush, then only this request's blocks remain
    p.on_complete(0, req([42, 43], pred=6, true=0), 0.0)
    assert p.flushes == 1
    assert p.predict(0, [1, 2], 0.0) == 0 and p.predict(0, [42, 43], 0.0) == 2
