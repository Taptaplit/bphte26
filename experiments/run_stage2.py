from __future__ import annotations

import argparse
import json
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.hardware import write_environment
from src.stage2_benchmark import aggregate_summary, append_rows, benchmark_stage2_size, numpy_blas_report, summarize_raw, write_json
from src.stage2_outputs import figure_a_saxpy, figure_b_matmul, figure_c_breakdown, figure_d_search, figure_e_distribution
from src.stage2_search import Stage2SearchConfig, crossover_stats, default_stage2_limits, search_workload_boundaries


def run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def estimate_from_points(points: list[dict]) -> float | None:
    ordered = sorted(points, key=lambda p: p["problem_size"])
    for a, b in zip(ordered, ordered[1:]):
        if (a["delta_ms"] <= 0 <= b["delta_ms"]) or (a["delta_ms"] >= 0 >= b["delta_ms"]):
            return (a["problem_size"] + b["problem_size"]) / 2
    return None


def row_delta(summary: pd.DataFrame, workload: str, n: int, cpu_threads: int, boundary: str, session: int) -> dict | None:
    cpu = summary[(summary.workload == workload) & (summary.problem_size == n) & (summary.cpu_threads == cpu_threads) & (summary.device == "cpu") & (summary.timing_type == "operation") & (summary.session == session)]
    gpu_type = "kernel" if boundary == "gpu_kernel_only" else "end_to_end"
    gpu = summary[(summary.workload == workload) & (summary.problem_size == n) & (summary.cpu_threads == cpu_threads) & (summary.device == "gpu:cupy") & (summary.timing_boundary == boundary) & (summary.timing_type == gpu_type) & (summary.session == session)]
    if cpu.empty or gpu.empty:
        return None
    cpu_ms = float(cpu.iloc[0].median_ms)
    gpu_ms = float(gpu.iloc[0].median_ms)
    return {"problem_size": int(n), "cpu_median_ms": cpu_ms, "gpu_median_ms": gpu_ms, "delta_ms": gpu_ms - cpu_ms}


def build_stability(search_results: list[dict]) -> dict:
    out: dict = {}
    for workload in sorted({r["workload"] for r in search_results}):
        out[workload] = {}
        for boundary in ["gpu_kernel_only", "gpu_end_to_end"]:
            estimates = [
                r["boundaries"][boundary]["crossover_estimate"]
                for r in search_results
                if r["workload"] == workload and r["cpu_threads"] == 8 and r["boundaries"][boundary].get("crossover_estimate") is not None
            ]
            stats = crossover_stats(estimates)
            stats["estimates"] = estimates
            out[workload][boundary] = stats
    return out


def build_overhead(summary_csv: Path, stability_json: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv)
    stability = json.loads(stability_json.read_text(encoding="utf-8"))
    rows = []
    for workload in ["vector", "matmul"]:
        sizes = sorted(df[(df.workload == workload) & (df.cpu_threads == 8)]["problem_size"].unique())
        if not sizes:
            continue
        est = stability.get(workload, {}).get("gpu_end_to_end", {}).get("median")
        targets = [sizes[0], min(sizes, key=lambda x: abs(x - est)) if est else sizes[len(sizes) // 2], sizes[-1]]
        for n in dict.fromkeys(targets):
            parts = {}
            for timing in ["h2d", "kernel", "d2h", "end_to_end"]:
                row = df[(df.workload == workload) & (df.problem_size == n) & (df.cpu_threads == 8) & (df.device == "gpu:cupy") & (df.timing_boundary == "gpu_end_to_end") & (df.timing_type == timing)]
                if not row.empty:
                    parts[f"{timing}_ms" if timing != "end_to_end" else "gpu_end_to_end_ms"] = float(row.iloc[0].median_ms)
            cpu = df[(df.workload == workload) & (df.problem_size == n) & (df.cpu_threads == 8) & (df.device == "cpu") & (df.timing_type == "operation")]
            kres = df[(df.workload == workload) & (df.problem_size == n) & (df.cpu_threads == 8) & (df.device == "gpu:cupy") & (df.timing_boundary == "gpu_kernel_only") & (df.timing_type == "kernel")]
            if cpu.empty or kres.empty or "gpu_end_to_end_ms" not in parts:
                continue
            total = parts["gpu_end_to_end_ms"]
            rows.append(
                {
                    "workload": workload,
                    "problem_size": int(n),
                    **parts,
                    "h2d_fraction": parts.get("h2d_ms", 0) / total,
                    "kernel_fraction": parts.get("kernel_ms", 0) / total,
                    "d2h_fraction": parts.get("d2h_ms", 0) / total,
                    "cpu_ms": float(cpu.iloc[0].median_ms),
                    "gpu_kernel_only_ms": float(kres.iloc[0].median_ms),
                    "cpu_over_gpu_kernel_speedup": float(cpu.iloc[0].median_ms) / float(kres.iloc[0].median_ms),
                    "cpu_over_gpu_end_to_end_speedup": float(cpu.iloc[0].median_ms) / total,
                }
            )
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def build_kernel_wins_e2e_loses(summary_csv: Path, out_csv: Path) -> pd.DataFrame:
    df = pd.read_csv(summary_csv)
    rows = []
    for workload in ["vector", "matmul"]:
        sizes = sorted(df[(df.workload == workload) & (df.cpu_threads == 8)]["problem_size"].unique())
        for n in sizes:
            cpu = df[(df.workload == workload) & (df.problem_size == n) & (df.cpu_threads == 8) & (df.device == "cpu") & (df.timing_type == "operation")]
            kernel = df[(df.workload == workload) & (df.problem_size == n) & (df.cpu_threads == 8) & (df.device == "gpu:cupy") & (df.timing_boundary == "gpu_kernel_only") & (df.timing_type == "kernel")]
            e2e = df[(df.workload == workload) & (df.problem_size == n) & (df.cpu_threads == 8) & (df.device == "gpu:cupy") & (df.timing_boundary == "gpu_end_to_end") & (df.timing_type == "end_to_end")]
            if cpu.empty or kernel.empty or e2e.empty:
                continue
            cpu_ms, kernel_ms, e2e_ms = float(cpu.iloc[0].median_ms), float(kernel.iloc[0].median_ms), float(e2e.iloc[0].median_ms)
            if cpu_ms / kernel_ms > 1 and cpu_ms / e2e_ms < 1:
                rows.append({"workload": workload, "problem_size": int(n), "cpu_ms": cpu_ms, "gpu_kernel_only_ms": kernel_ms, "gpu_end_to_end_ms": e2e_ms, "kernel_speedup": cpu_ms / kernel_ms, "end_to_end_speedup": cpu_ms / e2e_ms})
    out = pd.DataFrame(rows)
    out.to_csv(out_csv, index=False)
    return out


def build_instructional_cases(env_path: Path, summary_csv: Path, stability_json: Path, regimes_csv: Path, out_json: Path) -> None:
    env = json.loads(env_path.read_text(encoding="utf-8"))
    summary = pd.read_csv(summary_csv)
    stability = json.loads(stability_json.read_text(encoding="utf-8"))
    regimes = pd.read_csv(regimes_csv) if regimes_csv.exists() else pd.DataFrame()
    machine = {"cpu": env["cpu"]["model"], "gpu": env["gpu"]["nvidia_smi"][0]["name"], "gpu_vram_mib": env["gpu"]["nvidia_smi"][0]["memory_total_mib"], "blas_threads": 8}
    vector_large = summary[(summary.workload == "vector") & (summary.problem_size == summary[summary.workload == "vector"].problem_size.max()) & (summary.cpu_threads == 8)]
    mat_cross = stability.get("matmul", {}).get("gpu_end_to_end", {})
    cases = [
        {
            "claim": "GPUs are always faster than CPUs for parallel numerical workloads.",
            "prediction_options": ["TRUE", "FALSE", "DEPENDS"],
            "learner_prediction": None,
            "machine": machine,
            "evidence": {
                "vector_largest_tested": vector_large[["device", "timing_boundary", "timing_type", "median_ms"]].to_dict("records"),
                "matmul_end_to_end_crossover": mat_cross,
            },
            "counterexample": "On this machine, SAXPY remained CPU-faster end-to-end at the largest safely tested vector size, while matrix multiplication crossed over only in a workload-dependent region.",
            "explanation": "The measured data show that a GPU advantage is not automatic. For SAXPY, data movement and low arithmetic intensity kept end-to-end GPU time above CPU operation time. Matrix multiplication eventually benefited from higher arithmetic intensity, producing a measured crossover region rather than a universal size.",
            "concepts": ["arithmetic intensity", "data movement", "machine-specific crossover", "median/IQR benchmarking"],
            "hardware_workload_dependency_warning": "These results are specific to the measured Dell Precision 5560, NVIDIA T1200 GPU, NumPy/OpenBLAS, CuPy, and workload implementations.",
        },
        {
            "claim": "If the GPU kernel is faster than the CPU computation, the whole GPU application will be faster.",
            "prediction_options": ["TRUE", "FALSE", "DEPENDS"],
            "learner_prediction": None,
            "machine": machine,
            "evidence": regimes.head(10).to_dict("records"),
            "counterexample": "Measured regimes exist when the GPU kernel-only timing beats the CPU operation, but GPU end-to-end timing including transfers is still slower.",
            "explanation": "Kernel-only measurements answer a different question from full application measurements. When host-to-device and device-to-host transfers are included, the total GPU path can lose even if resident GPU computation wins.",
            "concepts": ["kernel-only timing", "end-to-end timing", "PCIe transfer overhead", "benchmark boundary definitions"],
            "hardware_workload_dependency_warning": "The specific sizes and speedups are hardware/workload dependent and should not be generalized beyond this run.",
        },
    ]
    out_json.write_text(json.dumps(cases, indent=2), encoding="utf-8")


def write_reflection_questions(path: Path) -> None:
    path.write_text(
        "\n".join(
            [
                "# Student Reflection Questions",
                "",
                "1. What did I originally expect about when GPUs would outperform CPUs, and why?",
                "2. Which measured result surprised me the most?",
                "3. What did I learn about host/device transfer overhead from the kernel-only versus end-to-end results?",
                "4. How did controlling CPU BLAS thread count change my interpretation of the benchmark?",
                "5. What benchmarking or measurement problem was hardest to handle rigorously?",
                "6. What failed or behaved unexpectedly during the project, and how did I respond?",
                "7. How has this project changed my understanding of hardware-aware HPC performance?",
                "",
            ]
        ),
        encoding="utf-8",
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--sessions", type=int, default=5)
    parser.add_argument("--vector-sessions", type=int, default=1)
    args = parser.parse_args()

    rid = run_id()
    stage2 = ROOT / "results" / "stage2"
    raw_csv = stage2 / "raw" / f"stage2_observations_{rid}.csv"
    processed = stage2 / "processed"
    figures = ROOT / "figures" / "stage2"
    processed.mkdir(parents=True, exist_ok=True)
    figures.mkdir(parents=True, exist_ok=True)

    env = write_environment(stage2 / f"environment_{rid}.json")
    (stage2 / "environment_latest.json").write_text((stage2 / f"environment_{rid}.json").read_text(encoding="utf-8"), encoding="utf-8")
    write_json(processed / "blas_numpy_threading.json", numpy_blas_report())
    limits = default_stage2_limits(env, quick=args.quick)
    if not args.quick:
        limits["vector"]["max_size"] = min(limits["vector"]["max_size"], 16_777_216)
    reps = args.reps if args.reps is not None else (5 if args.quick else 20)
    sessions = 1 if args.quick else args.sessions
    vector_sessions = 1 if args.quick else args.vector_sessions

    search_results = []
    for session in range(sessions):
        cfg = Stage2SearchConfig(
            limits["matmul"]["min_size"],
            limits["matmul"]["max_size"],
            cpu_threads=8,
            session=session,
            reps=reps,
            warmups=2 if args.quick else 3,
            raw_csv=str(raw_csv),
        )
        search_results.append(search_workload_boundaries("matmul", cfg))
    for session in range(vector_sessions):
        cfg = Stage2SearchConfig(
            limits["vector"]["min_size"],
            limits["vector"]["max_size"],
            cpu_threads=8,
            session=session,
            reps=reps,
            warmups=2 if args.quick else 3,
            raw_csv=str(raw_csv),
        )
        search_results.append(search_workload_boundaries("vector", cfg))

    one_thread_cfg = Stage2SearchConfig(32, limits["matmul"]["max_size"], cpu_threads=1, session=100, reps=reps, warmups=2 if args.quick else 3, raw_csv=str(raw_csv))
    search_results.append(search_workload_boundaries("matmul", one_thread_cfg))

    session_summary_csv = processed / f"session_summary_{rid}.csv"
    aggregate_csv = processed / f"aggregate_summary_{rid}.csv"
    session_summary = summarize_raw(raw_csv, session_summary_csv)
    aggregate = aggregate_summary(session_summary_csv, aggregate_csv)
    latest_summary = processed / "aggregate_summary_latest.csv"
    aggregate.to_csv(latest_summary, index=False)

    search_json = processed / f"search_results_{rid}.json"
    write_json(search_json, search_results)
    (processed / "search_results_latest.json").write_text(search_json.read_text(encoding="utf-8"), encoding="utf-8")

    stability = build_stability(search_results)
    stability_json = processed / "crossover_stability.json"
    write_json(stability_json, stability)

    overhead_csv = processed / "gpu_overhead_decomposition.csv"
    build_overhead(latest_summary, stability_json, overhead_csv)
    regimes_csv = processed / "kernel_wins_e2e_loses.csv"
    build_kernel_wins_e2e_loses(latest_summary, regimes_csv)

    # Dense reference and fixed-grid comparison for matmul end-to-end.
    mat_est = stability.get("matmul", {}).get("gpu_end_to_end", {}).get("median") or 1024
    dense_sizes = list(range(max(32, int(mat_est) - 256), min(limits["matmul"]["max_size"], int(mat_est) + 256) + 1, 32))
    fixed_sizes = sorted(set([32, 64, 128, 256, 512, 768, 1024, 1280, 1536, limits["matmul"]["max_size"]]))
    comparison = {"adaptive": {}, "fixed_grid": {}, "dense_reference": {}}
    for label, sizes, session_id in [("dense_reference", dense_sizes, 200), ("fixed_grid", fixed_sizes, 201)]:
        before = pd.read_csv(raw_csv).shape[0] if raw_csv.exists() else 0
        start = datetime.now(timezone.utc)
        for n in sizes:
            rows = benchmark_stage2_size("matmul", int(n), 8, session_id, reps=reps, warmups=2 if args.quick else 3, seed=session_id + int(n))
            append_rows(raw_csv, rows)
        session_summary = summarize_raw(raw_csv, session_summary_csv)
        pts = [row_delta(session_summary, "matmul", int(n), 8, "gpu_end_to_end", session_id) for n in sizes]
        pts = [p for p in pts if p]
        comparison[label] = {
            "sampled_sizes": sizes,
            "distinct_problem_sizes": len(set(sizes)),
            "raw_rows_added": int(pd.read_csv(raw_csv).shape[0] - before),
            "crossover_estimate": estimate_from_points(pts),
            "elapsed_seconds": (datetime.now(timezone.utc) - start).total_seconds(),
            "points": pts,
        }
    adaptive = [r for r in search_results if r["workload"] == "matmul" and r["cpu_threads"] == 8][0]
    adaptive_est = adaptive["boundaries"]["gpu_end_to_end"]["crossover_estimate"]
    dense_est = comparison["dense_reference"]["crossover_estimate"]
    comparison["adaptive"] = {
        "sampled_sizes": adaptive["tested_problem_sizes"],
        "distinct_problem_sizes": adaptive["distinct_problem_sizes"],
        "crossover_estimate": adaptive_est,
        "elapsed_seconds": adaptive["elapsed_seconds"],
    }
    for key in ["adaptive", "fixed_grid", "dense_reference"]:
        est = comparison[key].get("crossover_estimate")
        comparison[key]["absolute_error_vs_dense"] = abs(est - dense_est) if est and dense_est else None
    comparison_json = processed / "adaptive_vs_fixed_comparison.json"
    write_json(comparison_json, comparison)

    # Refresh aggregate after comparison measurements.
    session_summary = summarize_raw(raw_csv, session_summary_csv)
    aggregate = aggregate_summary(session_summary_csv, aggregate_csv)
    aggregate.to_csv(latest_summary, index=False)

    build_instructional_cases(stage2 / "environment_latest.json", latest_summary, stability_json, regimes_csv, processed / "instructional_cases.json")
    write_reflection_questions(ROOT / "student_reflection_questions.md")

    figure_a_saxpy(latest_summary, figures / "figure_a_saxpy_boundaries.svg", figures / "figure_a_saxpy_boundaries.pdf")
    figure_b_matmul(latest_summary, stability_json, figures / "figure_b_matmul_crossover.svg", figures / "figure_b_matmul_crossover.pdf")
    figure_c_breakdown(overhead_csv, figures / "figure_c_gpu_breakdown.svg", figures / "figure_c_gpu_breakdown.pdf")
    figure_d_search(comparison_json, figures / "figure_d_adaptive_vs_fixed.svg", figures / "figure_d_adaptive_vs_fixed.pdf")
    figure_e_distribution(stability_json, figures / "figure_e_crossover_distribution.svg", figures / "figure_e_crossover_distribution.pdf")

    manifest = {
        "run_id": rid,
        "raw_csv": raw_csv.relative_to(ROOT).as_posix(),
        "new_raw_measurements": int(pd.read_csv(raw_csv).shape[0]),
        "reps": reps,
        "primary_sessions": sessions,
        "vector_sessions": vector_sessions,
        "limits": limits,
    }
    write_json(processed / f"manifest_{rid}.json", manifest)
    write_json(processed / "manifest_latest.json", manifest)
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
