from dataclasses import replace

import pytest

from phantomhit import POLICIES, SimConfig, Simulator, WorkloadConfig, simulate, summarize

SMALL = SimConfig(
    n_workers=4,
    capacity_blocks=1024,
    workload=WorkloadConfig(session_rate=1.5, duration_s=300, n_system_prompts=8),
)
STRESS = replace(SMALL, restart_mean_s=120, cap_jitter=0.3)


@pytest.mark.parametrize("policy", POLICIES)
def test_every_policy_runs_and_is_sane(policy):
    cfg = replace(STRESS, policy=policy, n_replicas=2)
    sim = Simulator(cfg)
    done = sim.run()
    assert done, "no requests completed"
    for r in done:
        assert 0 <= r.true_blocks <= len(r.prompt_hashes)
        assert r.arrival <= r.start <= r.first_token <= r.finish
        assert r.first_token - r.start >= cfg.t_overhead - 1e-12
    for w in sim.workers:
        assert w.running is None and not w.queue
        assert len(w.cache) <= w.cache.capacity
    s = summarize(cfg, done, sim.workers)
    assert 0 <= s["hit_rate"] <= 1 and 0 <= s["phantom_rate"] <= 1


def test_deterministic():
    cfg = replace(STRESS, policy="shadow_fb")
    assert simulate(cfg) == simulate(cfg)


def test_seed_changes_result():
    assert simulate(replace(SMALL, seed=1)) != simulate(replace(SMALL, seed=2))


def test_all_turns_served():
    """Closed loop: every turn of every session that fits the context is served."""
    cfg = replace(SMALL, policy="oracle")
    sim = Simulator(cfg)
    done = sim.run()
    for s in sim.wl.sessions:
        served = [r for r in done if r.sid == s.sid]
        assert [r.turn for r in served] == list(range(len(served)))


def test_oracle_has_no_phantoms_without_queueing_races():
    s = simulate(replace(SMALL, policy="oracle"))
    assert s["phantom_rate"] < 0.01


def test_shadow_is_near_exact_in_the_clean_case():
    """1 router replica, no restarts, no jitter, true capacity known:
    an LRU shadow fed with completions tracks the engine almost exactly."""
    s = simulate(replace(SMALL, policy="shadow"))
    o = simulate(replace(SMALL, policy="oracle"))
    assert s["phantom_rate"] < 0.03
    assert abs(s["hit_rate"] - o["hit_rate"]) < 0.02


def test_cache_awareness_beats_blind_routing():
    rr = simulate(replace(STRESS, policy="round_robin"))
    fb = simulate(replace(STRESS, policy="shadow_fb"))
    assert fb["hit_rate"] > rr["hit_rate"] + 0.1
    assert fb["ttft_mean_ms"] < rr["ttft_mean_ms"]


def test_feedback_cuts_phantoms_under_stress():
    led = simulate(replace(STRESS, policy="ledger"))
    sh = simulate(replace(STRESS, policy="shadow", shadow_capacity_scale=2.0))
    fb = simulate(replace(STRESS, policy="shadow_fb", shadow_capacity_scale=2.0))
    assert fb["phantom_rate"] < sh["phantom_rate"] / 2
    assert fb["phantom_rate"] < led["phantom_rate"] / 2


def test_oracle_is_replica_invariant():
    a = simulate(replace(STRESS, policy="oracle", n_replicas=1))
    b = simulate(replace(STRESS, policy="oracle", n_replicas=8))
    assert abs(a["hit_rate"] - b["hit_rate"]) < 0.03


def test_unknown_policy():
    with pytest.raises(ValueError):
        Simulator(replace(SMALL, policy="nope"))
