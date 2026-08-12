from __future__ import annotations

import numpy as np


def vector_inputs(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.float32]:
    rng = np.random.default_rng(seed)
    x = rng.random(n, dtype=np.float32)
    y = rng.random(n, dtype=np.float32)
    return x, y, np.float32(2.5)


def matmul_inputs(n: int, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    a = rng.random((n, n), dtype=np.float32)
    b = rng.random((n, n), dtype=np.float32)
    return a, b


def vector_saxpy(x: np.ndarray, y: np.ndarray, alpha: np.float32) -> np.ndarray:
    return alpha * x + y


def matmul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return a @ b


def expected_bytes(workload: str, n: int) -> int:
    if workload == "vector":
        return 3 * n * np.dtype(np.float32).itemsize
    if workload == "matmul":
        return 3 * n * n * np.dtype(np.float32).itemsize
    raise ValueError(f"unknown workload: {workload}")

