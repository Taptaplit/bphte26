from __future__ import annotations

import csv
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from . import cpu_kernels
from .gpu_kernels import NoGpuBackend, run_matmul_once, run_vector_once


@dataclass
class Observation:
    workload: str
    problem_size: int
    device: str
    timing_type: str
    trial: int
    runtime_ms: float
    correct: bool
    timestamp: str


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def median_iqr(values: list[float]) -> dict:
    if not values:
        return {"median_ms": None, "iqr_ms": None, "q1_ms": None, "q3_ms": None}
    arr = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {"median_ms": float(med), "iqr_ms": float(q3 - q1), "q1_ms": float(q1), "q3_ms": float(q3)}


def _time_cpu(fn) -> tuple[float, object]:
    start = time.perf_counter_ns()
    value = fn()
    end = time.perf_counter_ns()
    return (end - start) / 1_000_000.0, value


def benchmark_size(workload: str, n: int, reps: int = 20, warmups: int = 3, seed: int = 0, gpu_backend: str | None = None) -> list[Observation]:
    observations: list[Observation] = []
    if workload == "vector":
        x, y, alpha = cpu_kernels.vector_inputs(n, seed)
        cpu_fn = lambda: cpu_kernels.vector_saxpy(x, y, alpha)
        expected = cpu_fn()
        gpu_fn = lambda: run_vector_once(x, y, alpha, expected, gpu_backend)
    elif workload == "matmul":
        a, b = cpu_kernels.matmul_inputs(n, seed)
        cpu_fn = lambda: cpu_kernels.matmul(a, b)
        expected = cpu_fn()
        gpu_fn = lambda: run_matmul_once(a, b, expected, gpu_backend)
    else:
        raise ValueError(f"unknown workload: {workload}")

    for _ in range(warmups):
        cpu_fn()
    for trial in range(reps):
        runtime_ms, got = _time_cpu(cpu_fn)
        correct = bool(np.allclose(got, expected, rtol=1e-4 if workload == "vector" else 1e-3, atol=1e-5 if workload == "vector" else 1e-2))
        observations.append(Observation(workload, n, "cpu", "end_to_end", trial, runtime_ms, correct, now()))

    try:
        for _ in range(warmups):
            gpu_fn()
        for trial in range(reps):
            timing = gpu_fn()
            for timing_type, runtime_ms in [
                ("h2d", timing.h2d_ms),
                ("kernel", timing.kernel_ms),
                ("d2h", timing.d2h_ms),
                ("end_to_end", timing.end_to_end_ms),
            ]:
                observations.append(Observation(workload, n, f"gpu:{timing.backend}", timing_type, trial, runtime_ms, timing.correct, now()))
    except NoGpuBackend as exc:
        observations.append(Observation(workload, n, "gpu:unavailable", "error", 0, float("nan"), False, f"{now()} {exc}"))
    return observations


def append_observations(path: str | Path, observations: list[Observation]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(observations[0]).keys()))
        if not exists:
            writer.writeheader()
        for obs in observations:
            writer.writerow(asdict(obs))


def summarize_observations(observations: list[Observation]) -> list[dict]:
    groups: dict[tuple[str, int, str, str], list[Observation]] = {}
    for obs in observations:
        if np.isfinite(obs.runtime_ms):
            groups.setdefault((obs.workload, obs.problem_size, obs.device, obs.timing_type), []).append(obs)
    rows = []
    for (workload, n, device, timing_type), items in sorted(groups.items()):
        stats = median_iqr([x.runtime_ms for x in items])
        rows.append(
            {
                "workload": workload,
                "problem_size": n,
                "device": device,
                "timing_type": timing_type,
                "reps": len(items),
                "all_correct": all(x.correct for x in items),
                **stats,
            }
        )
    return rows

