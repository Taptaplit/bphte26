from __future__ import annotations

import math

import numpy as np

from src import cpu_kernels
from src.benchmark import median_iqr
from src.crossover_search import safe_max_size


def test_vector_kernel_matches_formula():
    x, y, alpha = cpu_kernels.vector_inputs(16, seed=4)
    got = cpu_kernels.vector_saxpy(x, y, alpha)
    assert np.allclose(got, alpha * x + y)


def test_matmul_shape_and_values():
    a, b = cpu_kernels.matmul_inputs(8, seed=5)
    got = cpu_kernels.matmul(a, b)
    assert got.shape == (8, 8)
    assert np.allclose(got, a @ b)


def test_median_iqr():
    stats = median_iqr([1, 2, 3, 4, 5])
    assert stats["median_ms"] == 3.0
    assert math.isclose(stats["iqr_ms"], 2.0)


def test_safe_limits_reduce_sizes():
    assert safe_max_size("matmul", 10_000, ram_bytes=1200, vram_mib=None, safety_fraction=1.0) == 10
    assert safe_max_size("vector", 10_000, ram_bytes=1200, vram_mib=None, safety_fraction=1.0) == 100

