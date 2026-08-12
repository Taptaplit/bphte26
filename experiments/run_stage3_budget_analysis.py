from __future__ import annotations

import json
import math
import time
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "stage3" / "processed"


def load_oracle() -> pd.DataFrame:
    summary = pd.read_csv(ROOT / "results" / "stage2" / "processed" / "aggregate_summary_latest.csv")
    cpu = summary[
        (summary.workload == "matmul")
        & (summary.cpu_threads == 8)
        & (summary.device == "cpu")
        & (summary.timing_boundary == "cpu_operation")
        & (summary.timing_type == "operation")
    ][["problem_size", "median_ms", "iqr_ms"]].rename(columns={"median_ms": "cpu_ms", "iqr_ms": "cpu_iqr_ms"})
    gpu = summary[
        (summary.workload == "matmul")
        & (summary.cpu_threads == 8)
        & (summary.device == "gpu:cupy")
        & (summary.timing_boundary == "gpu_end_to_end")
        & (summary.timing_type == "end_to_end")
    ][["problem_size", "median_ms", "iqr_ms"]].rename(columns={"median_ms": "gpu_ms", "iqr_ms": "gpu_iqr_ms"})
    oracle = cpu.merge(gpu, on="problem_size")
    oracle["delta_ms"] = oracle["gpu_ms"] - oracle["cpu_ms"]
    return oracle.sort_values("problem_size").reset_index(drop=True)


def estimate(points: pd.DataFrame) -> float | None:
    pts = points.sort_values("problem_size")
    for a, b in zip(pts.iloc[:-1].itertuples(), pts.iloc[1:].itertuples()):
        if (a.delta_ms <= 0 <= b.delta_ms) or (a.delta_ms >= 0 >= b.delta_ms):
            # Linear interpolation is used only for estimation from measured points.
            if b.delta_ms == a.delta_ms:
                return (a.problem_size + b.problem_size) / 2
            frac = abs(a.delta_ms) / (abs(a.delta_ms) + abs(b.delta_ms))
            return float(a.problem_size + frac * (b.problem_size - a.problem_size))
    return None


def nearest_available(n: float, available: list[int], used: set[int]) -> int | None:
    unused = [x for x in available if x not in used]
    if not unused:
        return None
    return min(unused, key=lambda x: (abs(x - n), x))


def fixed_log_grid(oracle: pd.DataFrame, budget: int) -> pd.DataFrame:
    sizes = sorted(oracle.problem_size.astype(int).unique())
    lo, hi = min(sizes), max(sizes)
    desired = [round(math.exp(math.log(lo) + i * (math.log(hi) - math.log(lo)) / (budget - 1))) for i in range(budget)]
    used: set[int] = set()
    for n in desired:
        pick = nearest_available(n, sizes, used)
        if pick is not None:
            used.add(pick)
    while len(used) < budget:
        pick = nearest_available((lo + hi) / 2, sizes, used)
        if pick is None:
            break
        used.add(pick)
    return oracle[oracle.problem_size.isin(sorted(used))]


def adaptive_budget(oracle: pd.DataFrame, budget: int) -> pd.DataFrame:
    sizes = sorted(oracle.problem_size.astype(int).unique())
    used: set[int] = set()
    # Start with a plausible lab-style coarse scan.
    for n in [min(sizes), max(sizes)]:
        if len(used) < budget:
            used.add(n)
    probes = [64, 128, 256, 512, 1024, 2048]
    for target in probes:
        if len(used) >= budget:
            break
        pick = nearest_available(target, sizes, used)
        if pick is not None:
            used.add(pick)
        pts = oracle[oracle.problem_size.isin(used)]
        if estimate(pts) is not None:
            break
    while len(used) < budget:
        pts = oracle[oracle.problem_size.isin(used)].sort_values("problem_size")
        bracket = None
        for a, b in zip(pts.iloc[:-1].itertuples(), pts.iloc[1:].itertuples()):
            if (a.delta_ms <= 0 <= b.delta_ms) or (a.delta_ms >= 0 >= b.delta_ms):
                bracket = (a.problem_size, b.problem_size)
                break
        if bracket is None:
            largest_gap = max(zip(sizes[:-1], sizes[1:]), key=lambda p: p[1] - p[0])
            target = sum(largest_gap) / 2
        else:
            target = sum(bracket) / 2
        pick = nearest_available(target, sizes, used)
        if pick is None:
            break
        used.add(pick)
    return oracle[oracle.problem_size.isin(sorted(used))]


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    oracle = load_oracle()
    dense_region = oracle[(oracle.problem_size >= 872) & (oracle.problem_size <= 1384)]
    dense_estimate = estimate(dense_region)
    rows = []
    for budget in [6, 8, 10, 12, 16, 20]:
        start = time.perf_counter()
        adaptive = adaptive_budget(oracle, budget)
        adaptive_elapsed = time.perf_counter() - start
        start = time.perf_counter()
        fixed = fixed_log_grid(oracle, budget)
        fixed_elapsed = time.perf_counter() - start
        a_est = estimate(adaptive)
        f_est = estimate(fixed)
        rows.append(
            {
                "budget": budget,
                "dense_reference_estimate": dense_estimate,
                "adaptive_estimate": a_est,
                "adaptive_error": abs(a_est - dense_estimate) if a_est and dense_estimate else None,
                "adaptive_evaluation_count": len(adaptive),
                "adaptive_runtime_seconds": adaptive_elapsed,
                "adaptive_sampled_sizes": " ".join(map(str, adaptive.problem_size.astype(int).tolist())),
                "fixed_estimate": f_est,
                "fixed_error": abs(f_est - dense_estimate) if f_est and dense_estimate else None,
                "fixed_evaluation_count": len(fixed),
                "fixed_runtime_seconds": fixed_elapsed,
                "fixed_sampled_sizes": " ".join(map(str, fixed.problem_size.astype(int).tolist())),
            }
        )
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "search_budget_comparison.csv", index=False)
    dense_region.to_csv(OUT / "dense_reference_oracle.csv", index=False)
    summary = {
        "dense_reference_estimate": dense_estimate,
        "budgets": rows,
        "interpretation": "Budget-matched comparison uses archived Stage 2 measured medians as the oracle; no new timings were collected.",
    }
    (OUT / "search_budget_comparison.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(out.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

