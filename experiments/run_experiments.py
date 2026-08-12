from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.crossover_search import SearchConfig, safe_max_size, search_workload, summarize_raw_csv
from src.figures import gpu_breakdown_figure, runtime_figure, speedup_figure
from src.hardware import write_environment


def _gpu_vram_mib(env: dict) -> int | None:
    gpus = env.get("gpu", {}).get("nvidia_smi", [])
    if gpus:
        return gpus[0].get("memory_total_mib")
    return None


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--quick", action="store_true", help="Use fewer reps and smaller sizes for smoke testing.")
    parser.add_argument("--reps", type=int, default=None)
    parser.add_argument("--trials", type=int, default=3, help="Independent crossover-search trials.")
    args = parser.parse_args()

    env = write_environment(ROOT / "environment.json")
    ram = env.get("ram", {}).get("total_bytes")
    vram = _gpu_vram_mib(env)
    reps = args.reps if args.reps is not None else (3 if args.quick else 20)
    trials = 1 if args.quick else args.trials
    raw_csv = ROOT / "results" / "raw" / "benchmark_observations.csv"
    if raw_csv.exists():
        raw_csv.unlink()

    results = []
    for trial in range(trials):
        vector_max = safe_max_size("vector", 16_777_216 if not args.quick else 262_144, ram, vram)
        matmul_max = safe_max_size("matmul", 4096 if not args.quick else 384, ram, vram)
        configs = {
            "vector": SearchConfig(1024, vector_max, reps=reps, warmups=2 if args.quick else 3, seed=trial, raw_csv=str(raw_csv)),
            "matmul": SearchConfig(32, matmul_max, reps=reps, warmups=1 if args.quick else 3, seed=trial, raw_csv=str(raw_csv)),
        }
        for workload, config in configs.items():
            result = search_workload(workload, config)
            result["trial"] = trial
            results.append(result)

    processed_csv = ROOT / "results" / "processed" / "summary.csv"
    if raw_csv.exists():
        summary = summarize_raw_csv(raw_csv, processed_csv)
    else:
        summary = pd.DataFrame()
    result_json = ROOT / "results" / "processed" / "crossover_results.json"
    result_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    if not summary.empty:
        crossovers = {r["workload"]: r.get("crossover_estimate") for r in results if r.get("crossover_estimate")}
        runtime_figure(processed_csv, "vector", ROOT / "figures" / "figure1_vector_runtime.svg", crossovers.get("vector"), "Vector SAXPY CPU vs GPU runtime")
        runtime_figure(processed_csv, "matmul", ROOT / "figures" / "figure2_matmul_runtime.svg", crossovers.get("matmul"), "Matrix multiply CPU vs GPU runtime")
        gpu_breakdown_figure(processed_csv, ROOT / "figures" / "figure3_gpu_breakdown.svg")
        speedup_figure(processed_csv, ROOT / "figures" / "figure4_speedup.svg")
    print(f"Wrote {ROOT / 'environment.json'}")
    print(f"Wrote {raw_csv}")
    print(f"Wrote {processed_csv}")
    print(f"Wrote {result_json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
