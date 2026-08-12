from __future__ import annotations

import math
import random
import statistics
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .crossover_search import safe_max_size
from .stage2_benchmark import append_rows, benchmark_stage2_size, summarize_raw


@dataclass
class Stage2SearchConfig:
    min_size: int
    max_size: int
    cpu_threads: int
    session: int
    reps: int = 20
    warmups: int = 3
    factor: float = 2.0
    refine_steps: int = 6
    seed: int = 0
    raw_csv: str = "results/stage2/raw/stage2_observations.csv"


def _boundary_row(summary: pd.DataFrame, workload: str, n: int, cpu_threads: int, boundary: str, session: int) -> dict | None:
    cpu = summary[
        (summary.workload == workload)
        & (summary.problem_size == n)
        & (summary.cpu_threads == cpu_threads)
        & (summary.device == "cpu")
        & (summary.timing_boundary == "cpu_operation")
        & (summary.timing_type == "operation")
        & (summary.session == session)
    ]
    gpu_type = "kernel" if boundary == "gpu_kernel_only" else "end_to_end"
    gpu = summary[
        (summary.workload == workload)
        & (summary.problem_size == n)
        & (summary.cpu_threads == cpu_threads)
        & (summary.device.astype(str).str.startswith("gpu:"))
        & (summary.timing_boundary == boundary)
        & (summary.timing_type == gpu_type)
        & (summary.session == session)
    ]
    if cpu.empty or gpu.empty:
        return None
    cpu_ms = float(cpu.iloc[0].median_ms)
    gpu_ms = float(gpu.iloc[0].median_ms)
    return {
        "workload": workload,
        "problem_size": int(n),
        "cpu_threads": int(cpu_threads),
        "timing_boundary": boundary,
        "session": int(session),
        "cpu_median_ms": cpu_ms,
        "gpu_median_ms": gpu_ms,
        "delta_ms": gpu_ms - cpu_ms,
        "speedup_cpu_over_gpu": cpu_ms / gpu_ms if gpu_ms else None,
        "cpu_iqr_ms": float(cpu.iloc[0].iqr_ms),
        "gpu_iqr_ms": float(gpu.iloc[0].iqr_ms),
    }


def evaluate_size(workload: str, n: int, config: Stage2SearchConfig) -> pd.DataFrame:
    raw = Path(config.raw_csv)
    rows = benchmark_stage2_size(
        workload,
        n,
        cpu_threads=config.cpu_threads,
        session=config.session,
        reps=config.reps,
        warmups=config.warmups,
        seed=config.seed + config.session * 1000 + n,
    )
    append_rows(raw, rows)
    tmp_summary = summarize_raw(raw, raw.parent.parent / "processed" / "_live_session_summary.csv")
    return tmp_summary


def search_workload_boundaries(workload: str, config: Stage2SearchConfig) -> dict:
    start = time.perf_counter()
    tested: set[int] = set()
    points: dict[str, dict[int, dict]] = {"gpu_kernel_only": {}, "gpu_end_to_end": {}}

    def add_size(size: int) -> pd.DataFrame:
        tested.add(size)
        summary = evaluate_size(workload, size, config)
        for boundary in points:
            row = _boundary_row(summary, workload, size, config.cpu_threads, boundary, config.session)
            if row:
                points[boundary][size] = row
        return summary

    n = config.min_size
    while True:
        if n not in tested:
            add_size(n)
        next_n = int(max(n + 1, round(n * config.factor)))
        if next_n > config.max_size and n != config.max_size:
            n = config.max_size
            continue
        if next_n > config.max_size:
            break
        n = next_n

    results = {}
    for boundary in ["gpu_kernel_only", "gpu_end_to_end"]:
        results[boundary] = _refine_boundary(workload, config, tested, points[boundary], add_size, boundary)
    elapsed = time.perf_counter() - start
    return {
        "workload": workload,
        "cpu_threads": config.cpu_threads,
        "session": config.session,
        "tested_problem_sizes": sorted(tested),
        "distinct_problem_sizes": len(tested),
        "elapsed_seconds": elapsed,
        "boundaries": results,
    }


def _refine_boundary(workload, config, tested, points, add_size, boundary):
    ordered = [points[k] for k in sorted(points)]
    interval = None
    for a, b in zip(ordered, ordered[1:]):
        if math.copysign(1, a["delta_ms"]) != math.copysign(1, b["delta_ms"]):
            interval = [a["problem_size"], b["problem_size"]]
            break
    if interval is None:
        return {
            "status": "no_crossover_detected",
            "points": ordered,
            "crossover_interval": None,
            "crossover_estimate": None,
        }

    lo, hi = interval
    for _ in range(config.refine_steps):
        if hi - lo <= 1:
            break
        mid = (lo + hi) // 2
        if mid not in tested:
            add_size(mid)
        local = [points[k] for k in sorted(points) if lo <= k <= hi]
        for a, b in zip(local, local[1:]):
            if math.copysign(1, a["delta_ms"]) != math.copysign(1, b["delta_ms"]):
                lo, hi = a["problem_size"], b["problem_size"]
                break
    return {
        "status": "crossover_detected",
        "points": [points[k] for k in sorted(points)],
        "crossover_interval": [lo, hi],
        "crossover_estimate": (lo + hi) / 2,
    }


def crossover_stats(estimates: list[float], bootstrap_iterations: int = 5000, seed: int = 7) -> dict:
    if not estimates:
        return {"count": 0}
    out = {
        "count": len(estimates),
        "mean": statistics.mean(estimates),
        "median": statistics.median(estimates),
        "stdev": statistics.stdev(estimates) if len(estimates) > 1 else 0.0,
        "min": min(estimates),
        "max": max(estimates),
    }
    out["coefficient_of_variation"] = out["stdev"] / out["mean"] if out["mean"] else None
    if len(estimates) >= 5:
        rng = random.Random(seed)
        boots = []
        for _ in range(bootstrap_iterations):
            sample = [rng.choice(estimates) for _ in estimates]
            boots.append(statistics.median(sample))
        boots.sort()
        out["bootstrap_median_ci95"] = [boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots))]]
    else:
        out["bootstrap_median_ci95"] = None
    return out


def default_stage2_limits(env: dict, quick: bool = False) -> dict:
    ram = env.get("ram", {}).get("total_bytes")
    gpu = env.get("gpu", {}).get("nvidia_smi", [])
    vram = gpu[0].get("memory_total_mib") if gpu else None
    return {
        "vector": {
            "min_size": 1024,
            "max_size": safe_max_size("vector", 33_554_432 if not quick else 262_144, ram, vram, safety_fraction=0.45),
        },
        "matmul": {
            "min_size": 32,
            "max_size": safe_max_size("matmul", 2048 if not quick else 512, ram, vram, safety_fraction=0.45),
        },
    }

