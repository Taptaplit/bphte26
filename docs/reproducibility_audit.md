# Reproducibility Audit

Status: pass with documented limitations.

- Clean imports and `compileall` passed for `src`, `experiments`, and `tests`.
- Stage 1 raw data remain untouched at `results/raw/benchmark_observations.csv`.
- Stage 2 writes separate timestamped files under `results/stage2/raw/` and processed artifacts under `results/stage2/processed/`.
- `experiments/postprocess_stage2.py` regenerates Stage 2 processed summaries and figures from archived raw data without rerunning benchmarks.
- `experiments/run_stage3_budget_analysis.py` regenerates budget-matched search comparison from archived measured medians.
- CPU BLAS thread control uses `threadpoolctl`; every Stage 2 raw row records `cpu_threads`.
- GPU timing synchronizes CuPy streams before stopping timers.
- Numeric outputs are checked using `np.allclose`; final Stage 2 run has 18,720 true correctness flags.
- Avoidable hard-coded `C:\Users` paths were removed from README. Environment JSON files intentionally preserve exact local paths as provenance and should be redacted or regenerated before public release if desired.
