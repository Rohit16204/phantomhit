"""Command line: compare routing policies on one scenario.

phantomhit                       # all policies, default stress scenario
phantomhit -p oracle shadow_fb --replicas 4 --seeds 3
"""

from __future__ import annotations

import argparse
from dataclasses import replace

import numpy as np

from .experiments import BASE
from .sim import POLICIES, simulate
from .workload import WorkloadConfig


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(
        prog="phantomhit", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("-p", "--policies", nargs="+", default=list(POLICIES), choices=POLICIES)
    ap.add_argument("--workers", type=int, default=BASE.n_workers)
    ap.add_argument("--capacity", type=int, default=BASE.capacity_blocks, help="KV blocks per worker")
    ap.add_argument("--replicas", type=int, default=1, help="router replicas")
    ap.add_argument("--rate", type=float, default=3.0, help="new sessions per second")
    ap.add_argument("--duration", type=float, default=1200.0, help="simulated seconds")
    ap.add_argument("--restart-mean", type=float, default=600.0, help="0 disables restarts")
    ap.add_argument("--jitter", type=float, default=0.3, help="KV pool jitter fraction")
    ap.add_argument("--cap-scale", type=float, default=1.0, help="router capacity estimate / truth")
    ap.add_argument("--seeds", type=int, default=1)
    a = ap.parse_args(argv)

    cols = ["hit_rate", "phantom_rate", "missed_rate", "ttft_mean_ms", "ttft_p99_ms", "imbalance"]
    print(f"{'policy':15s}" + "".join(f"{c:>14s}" for c in cols))
    for p in a.policies:
        rs = []
        for seed in range(a.seeds):
            cfg = replace(
                BASE,
                policy=p,
                seed=seed,
                n_workers=a.workers,
                capacity_blocks=a.capacity,
                n_replicas=a.replicas,
                restart_mean_s=a.restart_mean or None,
                cap_jitter=a.jitter,
                shadow_capacity_scale=a.cap_scale,
                workload=WorkloadConfig(session_rate=a.rate, duration_s=a.duration),
            )
            rs.append(simulate(cfg))
        row = [np.mean([r[c] for r in rs]) for c in cols]
        fmt = ["{:>13.1%} ", "{:>13.1%} ", "{:>13.1%} ", "{:>14.0f}", "{:>14.0f}", "{:>14.2f}"]
        print(f"{p:15s}" + "".join(f.format(v) for f, v in zip(fmt, row)))


if __name__ == "__main__":
    main()
