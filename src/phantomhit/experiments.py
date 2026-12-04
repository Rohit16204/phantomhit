"""Reproduce every table and figure in the README.

python -m phantomhit.experiments --out results --figs figures [--seeds 5] [--jobs 2]
"""

from __future__ import annotations

import argparse
import csv
import itertools
import os
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

import numpy as np

from .sim import SimConfig, simulate
from .workload import WorkloadConfig

# Default stress scenario: 8 workers, 32k-token KV pool each, ~55-65% busy,
# a restart per worker every ~10 min, usable KV pool jitters by up to 30%.
BASE = SimConfig(
    restart_mean_s=600,
    cap_jitter=0.3,
    workload=WorkloadConfig(session_rate=3.0, duration_s=1200),
)

METRICS = [
    "hit_rate",
    "phantom_rate",
    "missed_rate",
    "ttft_mean_ms",
    "ttft_p99_ms",
    "imbalance",
    "utilization",
]

# Categorical palette, fixed order (validated reference palette, light surface).
COLORS = {
    "oracle": "#257de0",
    "shadow_fb": "#f47230",
    "shadow_sampled": "#00b894",
    "shadow": "#f2a600",
    "ledger_glru": "#ee7fac",
    "ledger": "#6a4ce2",
    "chbl": "#008a17",
}


def _run(args: tuple[str, dict]) -> dict:
    exp, kw = args
    cfg = replace(BASE, **kw)
    r = simulate(cfg)
    r.update({"experiment": exp, **{k: v for k, v in kw.items() if k != "policy"}})
    return r


def jobs(seeds: int) -> list[tuple[str, dict]]:
    out: list[tuple[str, dict]] = []
    S = range(seeds)
    main = [
        "round_robin",
        "least_work",
        "ledger",
        "ledger_ttl",
        "ledger_glru",
        "ledger_fb",
        "shadow",
        "shadow_fb",
        "chbl",
        "oracle",
    ]
    out += [("main", dict(policy=p, seed=s)) for p, s in itertools.product(main, S)]
    rep = ["ledger_glru", "shadow", "shadow_sampled", "shadow_fb", "chbl", "oracle"]
    out += [
        ("replicas", dict(policy=p, n_replicas=r, seed=s))
        for p, r, s in itertools.product(rep, [1, 2, 4, 8], S)
    ]
    out += [
        ("capacity_error", dict(policy=p, shadow_capacity_scale=c, seed=s))
        for p, c, s in itertools.product(["shadow", "shadow_fb"], [0.5, 0.75, 1.0, 1.5, 2.0], S)
    ]
    out += [
        ("pressure", dict(policy=p, capacity_blocks=c, seed=s))
        for p, c, s in itertools.product(
            ["ledger", "ledger_glru", "shadow_fb", "oracle"], [1024, 2048, 4096, 8192], S
        )
    ]
    return out


def aggregate(rows: list[dict], exp: str, by: list[str]) -> list[dict]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in rows:
        if r["experiment"] == exp:
            groups[tuple(r[k] for k in by)].append(r)
    out = []
    for key, rs in groups.items():
        row = dict(zip(by, key))
        row["n_seeds"] = len(rs)
        for m in METRICS:
            v = np.array([r[m] for r in rs])
            row[m] = float(v.mean())
            row[m + "_sd"] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        out.append(row)
    return out


def _read(path: str) -> list[dict]:
    with open(path) as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        for k, v in r.items():
            if k != "policy":
                r[k] = float(v)
    return rows


def write_csv(path: str, rows: list[dict]) -> None:
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def plot(agg: dict[str, list[dict]], figdir: str) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update(
        {
            "font.size": 10,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#999999",
            "axes.labelcolor": "#191919",
            "xtick.color": "#666666",
            "ytick.color": "#666666",
            "axes.grid": True,
            "grid.color": "#ececec",
            "grid.linewidth": 0.8,
            "lines.linewidth": 2,
            "lines.markersize": 6,
            "legend.frameon": False,
        }
    )

    def lines(ax, rows, x, y, policies, xlabel, ylabel, logx=False, pct=False):
        for p in policies:
            pts = sorted((r[x], r[y], r[y + "_sd"]) for r in rows if r["policy"] == p)
            if not pts:
                continue
            xs, ys, sd = map(np.array, zip(*pts))
            k = 100 if pct else 1
            ax.plot(xs, ys * k, marker="o", color=COLORS[p], label=p)
            ax.fill_between(xs, (ys - sd) * k, (ys + sd) * k, color=COLORS[p], alpha=0.12, lw=0)
        if logx:
            ax.set_xscale("log", base=2)
            ax.set_xticks(sorted({r[x] for r in rows}))
            ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(xlabel)
        ax.set_ylabel(ylabel)

    # Fig 1: router replicas
    rows = agg["replicas"]
    pols = ["oracle", "shadow_fb", "shadow_sampled", "shadow", "ledger_glru", "chbl"]
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    lines(
        axs[0],
        rows,
        "n_replicas",
        "phantom_rate",
        pols,
        "router replicas",
        "phantom-hit rate (%)",
        True,
        True,
    )
    lines(
        axs[1],
        rows,
        "n_replicas",
        "hit_rate",
        pols,
        "router replicas",
        "actual prefix-cache hit rate (%)",
        True,
        True,
    )
    lines(axs[2], rows, "n_replicas", "ttft_p99_ms", pols, "router replicas", "p99 TTFT (ms)", True)
    h, lab = axs[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=6, fontsize=9)
    fig.suptitle("More router replicas -> every cache belief without KV events goes stale", x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(os.path.join(figdir, "replicas.png"), dpi=150)
    plt.close(fig)

    # Fig 2: capacity misestimate
    rows = agg["capacity_error"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    lines(
        axs[0],
        rows,
        "shadow_capacity_scale",
        "phantom_rate",
        ["shadow", "shadow_fb"],
        "router's capacity estimate / true capacity",
        "phantom-hit rate (%)",
        pct=True,
    )
    lines(
        axs[1],
        rows,
        "shadow_capacity_scale",
        "ttft_p99_ms",
        ["shadow", "shadow_fb"],
        "router's capacity estimate / true capacity",
        "p99 TTFT (ms)",
    )
    axs[0].legend(loc="upper left", fontsize=8)
    fig.suptitle(
        "Feedback from usage.cached_tokens makes the shadow robust to a wrong capacity guess",
        x=0.01,
        ha="left",
    )
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "capacity_error.png"), dpi=150)
    plt.close(fig)

    # Fig 3: cache pressure
    rows = agg["pressure"]
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.6))
    pp = ["oracle", "shadow_fb", "ledger_glru", "ledger"]
    lines(
        axs[0],
        rows,
        "capacity_blocks",
        "phantom_rate",
        pp,
        "KV pool per worker (16-token blocks)",
        "phantom-hit rate (%)",
        True,
        True,
    )
    lines(
        axs[1],
        rows,
        "capacity_blocks",
        "ttft_p99_ms",
        pp,
        "KV pool per worker (16-token blocks)",
        "p99 TTFT (ms)",
        True,
    )
    axs[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Phantom hits grow as KV memory gets tighter", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "pressure.png"), dpi=150)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="results")
    ap.add_argument("--figs", default="figures")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--jobs", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--plot-only", action="store_true", help="re-plot from existing CSVs")
    a = ap.parse_args()
    if a.plot_only:
        agg = {n: _read(os.path.join(a.out, f"{n}.csv")) for n in ("replicas", "capacity_error", "pressure")}
        plot(agg, a.figs)
        return
    os.makedirs(a.out, exist_ok=True)
    os.makedirs(a.figs, exist_ok=True)
    js = jobs(a.seeds)
    with ProcessPoolExecutor(a.jobs) as ex:
        rows = list(ex.map(_run, js, chunksize=4))
    raw = [{k: v for k, v in r.items()} for r in rows]
    keys = sorted({k for r in raw for k in r})
    with open(os.path.join(a.out, "raw.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(raw)
    agg = {
        "main": aggregate(rows, "main", ["policy"]),
        "replicas": aggregate(rows, "replicas", ["policy", "n_replicas"]),
        "capacity_error": aggregate(rows, "capacity_error", ["policy", "shadow_capacity_scale"]),
        "pressure": aggregate(rows, "pressure", ["policy", "capacity_blocks"]),
    }
    for name, rs in agg.items():
        write_csv(os.path.join(a.out, f"{name}.csv"), rs)
    plot(agg, a.figs)
    print(f"{len(rows)} runs -> {a.out}/, {a.figs}/")


if __name__ == "__main__":
    main()
