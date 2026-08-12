from __future__ import annotations

import csv
import json
import os
import subprocess
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np
from threadpoolctl import threadpool_info, threadpool_limits

from .cpu_kernels import matmul_inputs, vector_inputs


ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("CUPY_CACHE_DIR", str(ROOT / ".cupy_cache"))


@dataclass
class Stage2Observation:
    workload: str
    problem_size: int
    cpu_threads: int
    device: str
    timing_boundary: str
    timing_type: str
    session: int
    repetition: int
    runtime_ms: float
    correct: bool
    timestamp: str
    gpu_temperature_c: float | None = None
    gpu_utilization_pct: float | None = None
    gpu_graphics_clock_mhz: float | None = None
    gpu_sm_clock_mhz: float | None = None
    gpu_memory_clock_mhz: float | None = None


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def time_ms(fn: Callable):
    start = time.perf_counter_ns()
    value = fn()
    end = time.perf_counter_ns()
    return (end - start) / 1_000_000.0, value


def nvidia_sample() -> dict:
    cmd = [
        "nvidia-smi",
        "--query-gpu=temperature.gpu,utilization.gpu,clocks.gr,clocks.sm,clocks.mem",
        "--format=csv,noheader,nounits",
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=5, check=False)
        if proc.returncode != 0 or not proc.stdout.strip():
            return {}
        parts = [p.strip() for p in proc.stdout.splitlines()[0].split(",")]
        keys = [
            "gpu_temperature_c",
            "gpu_utilization_pct",
            "gpu_graphics_clock_mhz",
            "gpu_sm_clock_mhz",
            "gpu_memory_clock_mhz",
        ]
        return {k: float(v) for k, v in zip(keys, parts) if v and v != "[N/A]"}
    except Exception:
        return {}


def append_rows(path: Path, rows: list[Stage2Observation]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    exists = path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(asdict(rows[0]).keys()))
        if not exists:
            writer.writeheader()
        for row in rows:
            writer.writerow(asdict(row))


def median_iqr(values: list[float]) -> dict:
    arr = np.asarray(values, dtype=float)
    q1, med, q3 = np.percentile(arr, [25, 50, 75])
    return {"median_ms": float(med), "iqr_ms": float(q3 - q1), "q1_ms": float(q1), "q3_ms": float(q3)}


def numpy_blas_report() -> dict:
    import io
    import platform
    import sys
    from contextlib import redirect_stdout, redirect_stderr

    buffer = io.StringIO()
    with redirect_stdout(buffer), redirect_stderr(buffer):
        np.show_config()
    env_keys = [
        "OPENBLAS_NUM_THREADS",
        "OMP_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
        "BLIS_NUM_THREADS",
    ]
    return {
        "timestamp": utc_now(),
        "python": sys.version,
        "platform": platform.platform(),
        "numpy_version": np.__version__,
        "threadpool_info": threadpool_info(),
        "numpy_show_config": buffer.getvalue(),
        "environment_variables": {k: os.environ.get(k) for k in env_keys},
    }


def _cpu_vector_op(x, y, alpha, out):
    np.multiply(x, alpha, out=out)
    np.add(out, y, out=out)
    return out


def _cpu_matmul_op(a, b, out):
    np.matmul(a, b, out=out)
    return out


def benchmark_stage2_size(
    workload: str,
    n: int,
    cpu_threads: int,
    session: int,
    reps: int = 20,
    warmups: int = 3,
    seed: int = 0,
) -> list[Stage2Observation]:
    import cupy as cp

    if workload == "vector":
        x, y, alpha = vector_inputs(n, seed)
        cpu_out = np.empty_like(x)
        cpu_fn = lambda: _cpu_vector_op(x, y, alpha, cpu_out)
        with threadpool_limits(limits=cpu_threads, user_api="blas"):
            expected = np.array(cpu_fn(), copy=True)
        gpu_shape = x.shape
    elif workload == "matmul":
        a, b = matmul_inputs(n, seed)
        cpu_out = np.empty((n, n), dtype=np.float32)
        cpu_fn = lambda: _cpu_matmul_op(a, b, cpu_out)
        with threadpool_limits(limits=cpu_threads, user_api="blas"):
            expected = np.array(cpu_fn(), copy=True)
        gpu_shape = expected.shape
    else:
        raise ValueError(f"unknown workload: {workload}")

    rows: list[Stage2Observation] = []
    tol = {"rtol": 1e-4, "atol": 1e-5} if workload == "vector" else {"rtol": 1e-3, "atol": 1e-2}

    with threadpool_limits(limits=cpu_threads, user_api="blas"):
        for _ in range(warmups):
            cpu_fn()
        for rep in range(reps):
            sample = nvidia_sample() if rep in (0, reps - 1) else {}
            runtime, got = time_ms(cpu_fn)
            rows.append(
                Stage2Observation(
                    workload,
                    n,
                    cpu_threads,
                    "cpu",
                    "cpu_operation",
                    "operation",
                    session,
                    rep,
                    runtime,
                    bool(np.allclose(got, expected, **tol)),
                    utc_now(),
                    **sample,
                )
            )

    if workload == "vector":
        gx = cp.asarray(x)
        gy = cp.asarray(y)
        gout = cp.empty(gpu_shape, dtype=cp.float32)
        cp.cuda.Stream.null.synchronize()

        def gpu_kernel():
            cp.multiply(gx, alpha, out=gout)
            cp.add(gout, gy, out=gout)
            cp.cuda.Stream.null.synchronize()
            return gout

        def gpu_e2e():
            start = time.perf_counter_ns()
            h2d, arrays = time_ms(lambda: (cp.asarray(x), cp.asarray(y)))
            lx, ly = arrays
            cp.cuda.Stream.null.synchronize()
            k0 = time.perf_counter_ns()
            lout = cp.empty_like(lx)
            cp.multiply(lx, alpha, out=lout)
            cp.add(lout, ly, out=lout)
            cp.cuda.Stream.null.synchronize()
            k1 = time.perf_counter_ns()
            d2h, host = time_ms(lambda: cp.asnumpy(lout))
            end = time.perf_counter_ns()
            return h2d, (k1 - k0) / 1_000_000.0, d2h, (end - start) / 1_000_000.0, host
    else:
        ga = cp.asarray(a)
        gb = cp.asarray(b)
        gout = cp.empty(gpu_shape, dtype=cp.float32)
        cp.cuda.Stream.null.synchronize()

        def gpu_kernel():
            cp.matmul(ga, gb, out=gout)
            cp.cuda.Stream.null.synchronize()
            return gout

        def gpu_e2e():
            start = time.perf_counter_ns()
            h2d, arrays = time_ms(lambda: (cp.asarray(a), cp.asarray(b)))
            la, lb = arrays
            cp.cuda.Stream.null.synchronize()
            k0 = time.perf_counter_ns()
            lout = cp.empty_like(la)
            cp.matmul(la, lb, out=lout)
            cp.cuda.Stream.null.synchronize()
            k1 = time.perf_counter_ns()
            d2h, host = time_ms(lambda: cp.asnumpy(lout))
            end = time.perf_counter_ns()
            return h2d, (k1 - k0) / 1_000_000.0, d2h, (end - start) / 1_000_000.0, host

    for _ in range(warmups):
        gpu_kernel()
    for rep in range(reps):
        sample = nvidia_sample() if rep in (0, reps - 1) else {}
        runtime, got = time_ms(gpu_kernel)
        host = cp.asnumpy(got)
        rows.append(
            Stage2Observation(
                workload,
                n,
                cpu_threads,
                "gpu:cupy",
                "gpu_kernel_only",
                "kernel",
                session,
                rep,
                runtime,
                bool(np.allclose(host, expected, **tol)),
                utc_now(),
                **sample,
            )
        )

    for _ in range(warmups):
        gpu_e2e()
    for rep in range(reps):
        sample = nvidia_sample() if rep in (0, reps - 1) else {}
        h2d, kernel, d2h, e2e, got = gpu_e2e()
        correct = bool(np.allclose(got, expected, **tol))
        for timing_type, runtime in [("h2d", h2d), ("kernel", kernel), ("d2h", d2h), ("end_to_end", e2e)]:
            rows.append(
                Stage2Observation(
                    workload,
                    n,
                    cpu_threads,
                    "gpu:cupy",
                    "gpu_end_to_end",
                    timing_type,
                    session,
                    rep,
                    runtime,
                    correct,
                    utc_now(),
                    **sample,
                )
            )
    return rows


def summarize_raw(raw_csv: Path, out_csv: Path) -> "pd.DataFrame":
    import pandas as pd

    df = pd.read_csv(raw_csv)
    df["runtime_ms"] = pd.to_numeric(df["runtime_ms"], errors="coerce")
    rows = []
    keys = ["workload", "problem_size", "cpu_threads", "device", "timing_boundary", "timing_type", "session"]
    for values, group in df.dropna(subset=["runtime_ms"]).groupby(keys):
        stats = median_iqr(group["runtime_ms"].astype(float).tolist())
        rows.append(
            dict(
                zip(keys, values),
                reps=len(group),
                all_correct=bool(group["correct"].astype(str).str.lower().eq("true").all()),
                **stats,
            )
        )
    out = pd.DataFrame(rows)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def aggregate_summary(session_summary_csv: Path, out_csv: Path) -> "pd.DataFrame":
    import pandas as pd

    df = pd.read_csv(session_summary_csv)
    keys = ["workload", "problem_size", "cpu_threads", "device", "timing_boundary", "timing_type"]
    rows = []
    for values, group in df.groupby(keys):
        rows.append(
            dict(
                zip(keys, values),
                sessions=group["session"].nunique(),
                reps=int(group["reps"].sum()),
                all_correct=bool(group["all_correct"].all()),
                median_ms=float(group["median_ms"].median()),
                iqr_ms=float(group["iqr_ms"].median()),
            )
        )
    out = pd.DataFrame(rows).sort_values(keys)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(out_csv, index=False)
    return out


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, sort_keys=True), encoding="utf-8")
