from __future__ import annotations

import time
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("CUPY_CACHE_DIR", str(Path(__file__).resolve().parents[1] / ".cupy_cache"))


@dataclass
class GpuTiming:
    h2d_ms: float
    kernel_ms: float
    d2h_ms: float
    end_to_end_ms: float
    correct: bool
    backend: str


class NoGpuBackend(RuntimeError):
    pass


def available_backend() -> str | None:
    try:
        import cupy as cp  # type: ignore

        _ = cp.cuda.runtime.getDeviceCount()
        return "cupy"
    except Exception:
        pass
    try:
        import torch  # type: ignore

        if torch.cuda.is_available():
            return "torch"
    except Exception:
        pass
    return None


def synchronize(backend: str, module: Any) -> None:
    if backend == "cupy":
        module.cuda.Stream.null.synchronize()
    elif backend == "torch":
        module.cuda.synchronize()


def _time_ms(fn) -> tuple[float, Any]:
    start = time.perf_counter_ns()
    value = fn()
    end = time.perf_counter_ns()
    return (end - start) / 1_000_000.0, value


def run_vector_once(x: np.ndarray, y: np.ndarray, alpha: np.float32, expected: np.ndarray, backend: str | None = None) -> GpuTiming:
    backend = backend or available_backend()
    if backend == "cupy":
        return _cupy_vector_once(x, y, alpha, expected)
    if backend == "torch":
        return _torch_vector_once(x, y, alpha, expected)
    raise NoGpuBackend("No CUDA Python backend is available. Install cupy-cuda12x or a CUDA-enabled torch build.")


def run_matmul_once(a: np.ndarray, b: np.ndarray, expected: np.ndarray, backend: str | None = None) -> GpuTiming:
    backend = backend or available_backend()
    if backend == "cupy":
        return _cupy_matmul_once(a, b, expected)
    if backend == "torch":
        return _torch_matmul_once(a, b, expected)
    raise NoGpuBackend("No CUDA Python backend is available. Install cupy-cuda12x or a CUDA-enabled torch build.")


def _cupy_vector_once(x: np.ndarray, y: np.ndarray, alpha: np.float32, expected: np.ndarray) -> GpuTiming:
    import cupy as cp  # type: ignore

    start = time.perf_counter_ns()
    h2d_ms, arrays = _time_ms(lambda: (cp.asarray(x), cp.asarray(y)))
    gx, gy = arrays
    synchronize("cupy", cp)
    k0 = time.perf_counter_ns()
    gz = alpha * gx + gy
    synchronize("cupy", cp)
    k1 = time.perf_counter_ns()
    d2h_ms, got = _time_ms(lambda: cp.asnumpy(gz))
    end = time.perf_counter_ns()
    return GpuTiming(h2d_ms, (k1 - k0) / 1_000_000.0, d2h_ms, (end - start) / 1_000_000.0, bool(np.allclose(got, expected, rtol=1e-4, atol=1e-5)), "cupy")


def _cupy_matmul_once(a: np.ndarray, b: np.ndarray, expected: np.ndarray) -> GpuTiming:
    import cupy as cp  # type: ignore

    start = time.perf_counter_ns()
    h2d_ms, arrays = _time_ms(lambda: (cp.asarray(a), cp.asarray(b)))
    ga, gb = arrays
    synchronize("cupy", cp)
    k0 = time.perf_counter_ns()
    gc = ga @ gb
    synchronize("cupy", cp)
    k1 = time.perf_counter_ns()
    d2h_ms, got = _time_ms(lambda: cp.asnumpy(gc))
    end = time.perf_counter_ns()
    return GpuTiming(h2d_ms, (k1 - k0) / 1_000_000.0, d2h_ms, (end - start) / 1_000_000.0, bool(np.allclose(got, expected, rtol=1e-3, atol=1e-2)), "cupy")


def _torch_vector_once(x: np.ndarray, y: np.ndarray, alpha: np.float32, expected: np.ndarray) -> GpuTiming:
    import torch  # type: ignore

    device = torch.device("cuda")
    start = time.perf_counter_ns()
    h2d_ms, arrays = _time_ms(lambda: (torch.as_tensor(x, device=device), torch.as_tensor(y, device=device)))
    gx, gy = arrays
    synchronize("torch", torch)
    k0 = time.perf_counter_ns()
    gz = alpha.item() * gx + gy
    synchronize("torch", torch)
    k1 = time.perf_counter_ns()
    d2h_ms, got = _time_ms(lambda: gz.cpu().numpy())
    end = time.perf_counter_ns()
    return GpuTiming(h2d_ms, (k1 - k0) / 1_000_000.0, d2h_ms, (end - start) / 1_000_000.0, bool(np.allclose(got, expected, rtol=1e-4, atol=1e-5)), "torch")


def _torch_matmul_once(a: np.ndarray, b: np.ndarray, expected: np.ndarray) -> GpuTiming:
    import torch  # type: ignore

    device = torch.device("cuda")
    start = time.perf_counter_ns()
    h2d_ms, arrays = _time_ms(lambda: (torch.as_tensor(a, device=device), torch.as_tensor(b, device=device)))
    ga, gb = arrays
    synchronize("torch", torch)
    k0 = time.perf_counter_ns()
    gc = ga @ gb
    synchronize("torch", torch)
    k1 = time.perf_counter_ns()
    d2h_ms, got = _time_ms(lambda: gc.cpu().numpy())
    end = time.perf_counter_ns()
    return GpuTiming(h2d_ms, (k1 - k0) / 1_000_000.0, d2h_ms, (end - start) / 1_000_000.0, bool(np.allclose(got, expected, rtol=1e-3, atol=1e-2)), "torch")
