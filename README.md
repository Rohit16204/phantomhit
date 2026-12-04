# phantomhit

**How often does your cache-aware LLM router believe in KV blocks that are already gone?**

[![CI](https://github.com/Rohit16204/phantomhit/actions/workflows/ci.yml/badge.svg)](https://github.com/Rohit16204/phantomhit/actions/workflows/ci.yml)
![python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)
![license](https://img.shields.io/badge/license-MIT-green)

Cache-aware routers (SGLang router, NVIDIA Dynamo, llm-d, Ray Serve) send each request to the
replica that already holds its prompt prefix in KV cache. Unless the engines stream KV events back,
the router only *guesses* what each replica holds, from a ledger of what it routed there. Engines
evict under memory pressure, restart, and lose usable KV memory when batches grow. None of that
reaches the router.

`phantomhit` is a small, fully tested discrete-event simulator for that gap. It measures a quantity
that routers don't expose today:

> **phantom-hit rate** = share of the prefix tokens the router *believed* were cached on the chosen
> worker that were actually gone when the request ran.

It also evaluates two cheap fixes that need **no KV-event plumbing**, only data every HTTP proxy
already has.

## Results (8 workers, 32k-token KV pool each, 5 seeds, mean ± sd)

Scenario: multi-turn chat with Zipf-popular system prompts, 35% of first turns carry a long
RAG document, about 55–65% busy, one restart per worker every ~10 min, and the usable KV pool varies by up
to 30%. Router replicas = 1 unless stated. Full CSVs are in [`results/`](results/).

| policy | what the router knows | phantom-hit rate | actual hit rate | mean TTFT | p99 TTFT |
|---|---|---:|---:|---:|---:|
| `round_robin` | nothing | – | 25.1% | 339 ms | 1134 ms |
| `least_work` | load only | – | 25.5% | 287 ms | 837 ms |
| `ledger` | every prefix it routed, never forgets | **52.5%** | 38.2% | 264 ms | 1058 ms |
| `ledger_ttl` | …expires after 120 s (Dynamo w/o KV events) | 52.2% | 38.5% | 264 ms | 1062 ms |
| `ledger_glru` | …global LRU, size cap (SGLang-style) | 12.3% | 41.3% | 227 ms | 771 ms |
| `ledger_fb` | ledger + flush on unexpected zero | 12.5% | 37.6% | 244 ms | 805 ms |
| `shadow` | per-worker LRU sized to KV capacity (this repo) | 8.7% | 43.0% | 219 ms | 740 ms |
| **`shadow_fb`** | shadow + `cached_tokens` feedback (this repo) | **0.8%** | 41.6% | 222 ms | **730 ms** |
| `chbl` | stateless consistent hashing, bounded loads | – | 36.1% | 321 ms | 1035 ms |
| `oracle` | exact caches (KV events, zero lag) | 0.0% | 42.8% | 218 ms | 719 ms |

**What this says**

1. **Naive ledgers are wrong about half the time.** A ledger without eviction believes in 52% more
   cached prefix than exists, and p99 TTFT is **47% worse** than exact knowledge. A 120 s TTL
   doesn't help at all: under real pressure, blocks die in seconds, not minutes.
2. **A capacity-aware shadow LRU gets you to oracle level without KV events.** The router mirrors
   each worker's eviction policy, fed with prompt + output of each completed response. That
   matches the oracle's hit rate (43.0% vs 42.8%).
3. **Feedback closes the rest.** OpenAI-compatible engines report
   `usage.prompt_tokens_details.cached_tokens`. Comparing it with the shadow's own prediction gives
   an error signal for free. The router shrinks its capacity estimate multiplicatively on a phantom
   hit, grows it additively on a missed hit, and flushes on an unexpected zero (a restart). That
   drives phantom hits to **0.8%**, with p99 within 2% of the oracle.
4. **Feedback is what makes it robust.** If the router's capacity guess is 2× too big, the plain
   shadow's phantom rate jumps to 36% and p99 to 954 ms. `shadow_fb` stays at 2.6% / 734 ms.

![capacity error](figures/capacity_error.png)

5. **Router replicas break everything that isn't fed KV events.** With N replicas behind an L4
   balancer, each replica sees only 1/N of the traffic. At 4 replicas every belief-based policy
   falls from ~43% to ~29% hit rate, while the oracle stays put. Scaling the shadow to C/N blocks
   (`shadow_sampled`, the SHARDS sampling argument) cuts phantom hits 3.7× (38.5% → 10.4%) and p99 by
   12%. **It cannot recover the hit rate**, because the missing information is *where other
   replicas sent things*. Past one replica you need shared state (KV events or replica sync), or
   stateless hashing (`chbl`), which keeps 36% hits at any replica count but pays for it in
   load-blind tail latency.

![replicas](figures/replicas.png)

6. **Phantom hits are a memory-pressure problem.** The ledger's phantom rate goes from 9% with a
   128k-token pool to 70% with a 16k-token pool. `shadow_fb` stays under 2% throughout.

![pressure](figures/pressure.png)

**Practical takeaway:** if you run one router replica without KV events, model the worker's
cache, not just your routing history, and close the loop with `cached_tokens`. If you run several
replicas, approximate mode is the wrong tool. Turn on KV events.

## How it works

```
sessions ─▶ L4 LB ─▶ router replica r ── predictor_r.predict(w, prefix) ──▶ cost(w) = load(w) + t_prefill·uncached(w)
                                                      ▲                                    │ argmin
                     response + usage.cached_tokens ──┘                                     ▼
                                                                 worker w: FIFO, real LRU KV pool (vLLM-style
                                                                 tail-first eviction), restarts, pool jitter
```

* **Blocks** are 16-token, chain-hashed like vLLM/SGLang (`blocks.py`); only full blocks are cached.
* **Workers** (`sim.py`) look up the longest cached prefix at service start, pin it, evict LRU to
  make room, and cache prompt + output at completion with the tail evicted first.
* **Predictors** (`predictors.py`) are the only thing that differs between policies. All of them
  share the same cost function and an accurate load signal, so differences come from cache beliefs
  alone.
* **Workload** (`workload.py`): closed-loop multi-turn sessions that resend the full history, Zipf
  system prompts, optional long first-turn document, lognormal output lengths, exponential think time.

## Quickstart

```bash
pip install -e ".[dev]"
phantomhit                                   # all policies, default stress scenario (<1 min)
phantomhit -p oracle shadow_fb ledger --replicas 4 --seeds 3
phantomhit --cap-scale 2.0 -p shadow shadow_fb   # router overestimates KV capacity 2x
python -m phantomhit.experiments --seeds 5   # regenerate results/ and figures/ (~20 min on 2 cores)
pytest -q                                    # 31 tests incl. property-based checks
```

## Testing

* `hypothesis` property tests: the LRU cache matches an obviously correct reference model on
  random operation sequences; block hashes are shared **iff** prefixes are shared; tail-first
  eviction always keeps the prefix.
* Simulator invariants for every policy: causality (`arrival ≤ start ≤ first token ≤ finish`), caches
  never exceed capacity, all queues drain, every session turn is served in order, deterministic per seed.
* Behavioural checks: the shadow is near-exact in the clean case, the oracle is replica-invariant,
  and feedback at least halves phantom hits under stress.
* CI runs lint + tests + a CLI smoke test on Python 3.10, 3.12 and 3.13.

## Limitations

* Workers are modelled as throughput-equivalent FIFO servers, not iteration-level batchers. Absolute
  milliseconds are illustrative. The comparisons between policies are the point.
* The synthetic workload follows the shape reported for chat and agent traffic, not a real trace.
  A Mooncake- or Azure-style trace loader would be a natural next step.
* `shadow_fb` assumes the engine's eviction is roughly LRU and that responses report cached tokens,
  as vLLM and SGLang do when configured to.

## Related work

* Preble: distributed prompt scheduling for prefix sharing (ICLR 2025), [arXiv:2407.00023](https://arxiv.org/abs/2407.00023)
* SGLang / RadixAttention and the SGLang cache-aware router, [arXiv:2312.07104](https://arxiv.org/abs/2312.07104)
* NVIDIA Dynamo KV-cache routing (`--no-kv-events`, TTL expiry), [docs](https://docs.nvidia.com/dynamo/dev/router/kv_cache_routing.html)
* llm-d approximate vs. precise prefix-cache routing, [docs](https://llm-d.ai/docs/architecture/advanced/kv-management/prefix-cache-aware-routing)
* Consistent hashing with bounded loads, Mirrokni, Thorup and Zadimoghaddam (SODA 2018)
* SHARDS: spatially hashed approximate reuse-distance sampling, Waldspurger et al. (FAST 2015)

## Author

**Rohit**, Independent AI & ML Systems Researcher ·
[ORCID 0009-0002-4758-0965](https://orcid.org/0009-0002-4758-0965) · [arXiv](https://arxiv.org/a/rm_b_1)

Companion to [TRIAGE](https://arxiv.org/abs/2611.01174), two-tier LLM serving with escalation.

## License

MIT
