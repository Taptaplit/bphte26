from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main() -> int:
    print('Statement: "GPUs are always faster than CPUs for parallel workloads."')
    prediction = input("Predict TRUE / FALSE / DEPENDS: ").strip().upper()
    print(f"You predicted: {prediction or '(blank)'}")
    cases_path = ROOT / "results" / "stage2" / "processed" / "instructional_cases.json"
    if cases_path.exists():
        cases = json.loads(cases_path.read_text(encoding="utf-8"))
        print("\nMeasured instructional cases:")
        for case in cases:
            print(f"\nClaim: {case['claim']}")
            print(f"Machine: {case['machine']['cpu']} + {case['machine']['gpu']}")
            print(f"Counterexample/boundary: {case['counterexample']}")
            print(case["explanation"])
            print("Concepts: " + ", ".join(case["concepts"]))
        return 0
    summary_path = ROOT / "results" / "processed" / "summary.csv"
    crossover_path = ROOT / "results" / "processed" / "crossover_results.json"
    if not summary_path.exists() or not crossover_path.exists():
        print("No processed measurements found. Run experiments/run_experiments.py first.")
        return 1
    summary = pd.read_csv(summary_path)
    crossovers = json.loads(crossover_path.read_text(encoding="utf-8"))
    print("\nMeasured result from this machine:")
    for workload in sorted(summary["workload"].unique()):
        cpu = summary[(summary["workload"] == workload) & (summary["device"] == "cpu") & (summary["timing_type"] == "end_to_end")]
        gpu = summary[(summary["workload"] == workload) & (summary["device"].astype(str).str.startswith("gpu:")) & (summary["timing_type"] == "end_to_end")]
        if gpu.empty:
            print(f"- {workload}: GPU backend unavailable, so the statement cannot be tested yet on this Python environment.")
            continue
        merged = cpu.merge(gpu, on=["workload", "problem_size"], suffixes=("_cpu", "_gpu"))
        faster_cpu = merged[merged["median_ms_cpu"] < merged["median_ms_gpu"]]
        faster_gpu = merged[merged["median_ms_gpu"] < merged["median_ms_cpu"]]
        print(f"- {workload}: CPU faster at {len(faster_cpu)} measured size(s), GPU faster at {len(faster_gpu)} measured size(s).")
        found = [r for r in crossovers if r["workload"] == workload and r.get("crossover_estimate")]
        if found:
            print(f"  Estimated crossover near problem size {found[-1]['crossover_estimate']}.")
    print("\nExplanation grounded in the measurements:")
    print("Small cases can be dominated by host/device transfers and launch overhead, while larger compute-intensive cases may amortize those costs.")
    print("The CSV files preserve every observation so this explanation can be audited against the raw timings.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
