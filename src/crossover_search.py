from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .benchmark import append_observations, benchmark_size, median_iqr, summarize_observations
from .cpu_kernels import expected_bytes


@dataclass
class SearchConfig:
    min_size: int
    max_size: int
    factor: float = 2.0
    reps: int = 20
    warmups: int = 3
    max_points: int = 20
    refine_steps: int = 6
    seed: int = 0
    raw_csv: str = "results/raw/benchmark_observations.csv"


def safe_max_size(workload: str, requested_max: int, ram_bytes: int | None = None, vram_mib: int | None = None, safety_fraction: float = 0.35) -> int:
    limits = [requested_max]
    if ram_bytes:
        byte_limit = int(ram_bytes * safety_fraction)
        if workload == "vector":
            limits.append(max(1, byte_limit // 12))
        elif workload == "matmul":
            limits.append(max(1, int((byte_limit / 12) ** 0.5)))
    if vram_mib:
        byte_limit = int(vram_mib * 1024 * 1024 * safety_fraction)
        if workload == "vector":
            limits.append(max(1, byte_limit // 12))
        elif workload == "matmul":
            limits.append(max(1, int((byte_limit / 12) ** 0.5)))
    return int(min(limits))


def _point_delta(summary_rows: list[dict], workload: str, n: int) -> dict | None:
    cpu = [r for r in summary_rows if r["workload"] == workload and r["problem_size"] == n and r["device"] == "cpu" and r["timing_type"] == "end_to_end"]
    gpu = [r for r in summary_rows if r["workload"] == workload and r["problem_size"] == n and str(r["device"]).startswith("gpu:") and r["timing_type"] == "end_to_end"]
    if not cpu or not gpu:
        return None
    row = {
        "workload": workload,
        "problem_size": n,
        "cpu_median_ms": cpu[0]["median_ms"],
        "gpu_median_ms": gpu[0]["median_ms"],
        "gpu_device": gpu[0]["device"],
        "delta_ms": gpu[0]["median_ms"] - cpu[0]["median_ms"],
        "speedup_cpu_over_gpu": cpu[0]["median_ms"] / gpu[0]["median_ms"] if gpu[0]["median_ms"] else None,
    }
    return row


def search_workload(workload: str, config: SearchConfig) -> dict:
    raw_path = Path(config.raw_csv)
    tested: dict[int, dict] = {}
    n = config.min_size
    for _ in range(config.max_points):
        observations = benchmark_size(workload, n, reps=config.reps, warmups=config.warmups, seed=config.seed)
        append_observations(raw_path, observations)
        point = _point_delta(summarize_observations(observations), workload, n)
        if point:
            tested[n] = point
            ordered = [tested[k] for k in sorted(tested)]
            for a, b in zip(ordered, ordered[1:]):
                if np.sign(a["delta_ms"]) != np.sign(b["delta_ms"]):
                    return _refine(workload, config, tested, a["problem_size"], b["problem_size"])
        next_n = int(max(n + 1, round(n * config.factor)))
        if next_n > config.max_size and n != config.max_size:
            n = config.max_size
            continue
        if next_n > config.max_size:
            break
        n = next_n
    return {"workload": workload, "status": "no_crossover_detected", "points": [tested[k] for k in sorted(tested)], "crossover_estimate": None}


def _refine(workload: str, config: SearchConfig, tested: dict[int, dict], lo: int, hi: int) -> dict:
    raw_path = Path(config.raw_csv)
    for _ in range(config.refine_steps):
        if hi - lo <= 1:
            break
        mid = (lo + hi) // 2
        if mid not in tested:
            observations = benchmark_size(workload, mid, reps=config.reps, warmups=config.warmups, seed=config.seed)
            append_observations(raw_path, observations)
            point = _point_delta(summarize_observations(observations), workload, mid)
            if point:
                tested[mid] = point
        ordered = [tested[k] for k in sorted(tested) if lo <= k <= hi]
        changed = False
        for a, b in zip(ordered, ordered[1:]):
            if np.sign(a["delta_ms"]) != np.sign(b["delta_ms"]):
                lo, hi = a["problem_size"], b["problem_size"]
                changed = True
                break
        if not changed:
            break
    points = [tested[k] for k in sorted(tested)]
    return {"workload": workload, "status": "crossover_detected", "points": points, "crossover_interval": [lo, hi], "crossover_estimate": (lo + hi) / 2}


def summarize_raw_csv(raw_csv: str | Path, processed_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(raw_csv)
    df = df[np.isfinite(pd.to_numeric(df["runtime_ms"], errors="coerce"))].copy()
    grouped = []
    for keys, group in df.groupby(["workload", "problem_size", "device", "timing_type"]):
        stats = median_iqr(group["runtime_ms"].astype(float).tolist())
        grouped.append(dict(zip(["workload", "problem_size", "device", "timing_type"], keys), reps=len(group), all_correct=bool(group["correct"].all()), **stats))
    out = pd.DataFrame(grouped).sort_values(["workload", "problem_size", "device", "timing_type"])
    processed_csv = Path(processed_csv)
    processed_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(processed_csv, index=False)
    return out
