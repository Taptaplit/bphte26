from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiments.run_stage2 import build_instructional_cases, build_kernel_wins_e2e_loses, build_overhead
from src.stage2_benchmark import aggregate_summary, summarize_raw
from src.stage2_outputs import figure_a_saxpy, figure_b_matmul, figure_c_breakdown, figure_d_search, figure_e_distribution


def main() -> int:
    manifest = json.loads((ROOT / "results" / "stage2" / "processed" / "manifest_latest.json").read_text(encoding="utf-8"))
    raw_csv = Path(manifest["raw_csv"])
    if not raw_csv.is_absolute():
        raw_csv = ROOT / raw_csv
    rid = manifest["run_id"]
    processed = ROOT / "results" / "stage2" / "processed"
    figures = ROOT / "figures" / "stage2"
    session_summary = processed / f"session_summary_{rid}.csv"
    aggregate_csv = processed / f"aggregate_summary_{rid}.csv"
    latest_summary = processed / "aggregate_summary_latest.csv"
    summarize_raw(raw_csv, session_summary)
    aggregate = aggregate_summary(session_summary, aggregate_csv)
    aggregate.to_csv(latest_summary, index=False)
    stability_json = processed / "crossover_stability.json"
    overhead_csv = processed / "gpu_overhead_decomposition.csv"
    build_overhead(latest_summary, stability_json, overhead_csv)
    regimes_csv = processed / "kernel_wins_e2e_loses.csv"
    build_kernel_wins_e2e_loses(latest_summary, regimes_csv)
    build_instructional_cases(ROOT / "results" / "stage2" / "environment_latest.json", latest_summary, stability_json, regimes_csv, processed / "instructional_cases.json")
    figure_a_saxpy(latest_summary, figures / "figure_a_saxpy_boundaries.svg", figures / "figure_a_saxpy_boundaries.pdf")
    figure_b_matmul(latest_summary, stability_json, figures / "figure_b_matmul_crossover.svg", figures / "figure_b_matmul_crossover.pdf")
    figure_c_breakdown(overhead_csv, figures / "figure_c_gpu_breakdown.svg", figures / "figure_c_gpu_breakdown.pdf")
    figure_d_search(processed / "adaptive_vs_fixed_comparison.json", figures / "figure_d_adaptive_vs_fixed.svg", figures / "figure_d_adaptive_vs_fixed.pdf")
    figure_e_distribution(stability_json, figures / "figure_e_crossover_distribution.svg", figures / "figure_e_crossover_distribution.pdf")
    print(f"Regenerated Stage 2 processed outputs for {rid}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
