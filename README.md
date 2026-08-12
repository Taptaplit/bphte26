# CrossOverTutor

Reproducibility artifact for the BPHTE26 extended abstract:

**CrossOverTutor: Machine-Specific Counterexamples for Teaching CPU-GPU Performance Tradeoffs**

## Overview

CrossOverTutor is a prototype instructional tool built around a prediction-observation-explanation loop:

`predict -> adaptive local benchmark search -> discover counterexample/performance boundary -> measurement-grounded explanation`

The prototype asks a learner to make a performance prediction, searches the learner's local CPU-GPU system, and reports a measured counterexample or crossover boundary. This repository supports a technical evaluation of an instructional artifact, not a learner-outcome study.

## Main Demonstrated Result

On the measured system, dense matrix multiplication at matrix dimension `n = 1120` produced the central counterexample:

| Timing boundary | Median runtime |
| --- | ---: |
| CPU operation | 23.383 ms |
| GPU kernel-only | 17.274 ms |
| GPU end-to-end | 31.279 ms |

The GPU-resident kernel was faster than the CPU operation, but the full GPU path including transfers required 1.34 times the CPU runtime. Across five controlled sessions, the GPU end-to-end crossover range was `n = 1020-1208`, with median `1128`.

These values are machine-, workload-, library-, and timing-boundary dependent. They should be read as a reproducible local instructional case, not as universal CPU/GPU thresholds.

## Hardware Used

- Intel Core i7-11850H CPU
- 8 physical cores / 16 logical cores
- NVIDIA T1200 Laptop GPU
- 32 GB RAM
- Windows 11

## Software

- Python 3.12.13
- NumPy 2.5.2
- CuPy 14.1.1
- OpenBLAS / scipy-openblas 0.3.34
- Primary CPU condition: 8 BLAS threads controlled with `threadpoolctl`

## Repository Structure

- `src/`: CPU/GPU kernels, benchmark helpers, hardware capture, and crossover search logic.
- `experiments/`: experiment entry points, Stage 2 postprocessing, learner demo, and manuscript/figure helpers.
- `tests/`: small correctness tests for core CPU kernels and utility functions.
- `results/`: archived raw measurements and processed summaries supporting the abstract.
- `figures/`: generated figures from archived measurements.
- `docs/`: methodology, reproducibility, citation, and claim-evidence audits.
- `submission/final_with_artifact/`: final BPHTE26 extended abstract PDF and source artifacts.

## Quick Start

Create an environment and install dependencies:

```powershell
python -m venv .venv
& .venv\Scripts\python.exe -m pip install --upgrade pip
& .venv\Scripts\python.exe -m pip install -r requirements.txt
```

Run the learner-facing demo from archived measurements:

```powershell
"DEPENDS" | & .venv\Scripts\python.exe experiments\learner_demo.py
```

Regenerate Stage 2 processed tables and figures from archived raw measurements without rerunning benchmarks:

```powershell
& .venv\Scripts\python.exe experiments\postprocess_stage2.py
```

Regenerate the manuscript figure/source bundle from archived measurements:

```powershell
& .venv\Scripts\python.exe experiments\build_stage4_submission.py
```

Reviewers should not need to rerun hours of benchmarks to reproduce the manuscript claims or figures.

## Reproducing the Paper Figure

The compact matrix timing figure used by the extended abstract is generated from the archived processed Stage 2 summaries:

```powershell
& .venv\Scripts\python.exe experiments\build_stage4_submission.py
```

The final submitted figure is also archived at:

```text
submission/final_with_artifact/manuscript_figure.pdf
```

## Full Experimental Rerun

A full rerun depends on local hardware, installed CUDA support, thermals, background load, and BLAS/library behavior. It may take substantially longer than the archived-data rebuild path.

```powershell
& .venv\Scripts\python.exe experiments\run_stage2.py --reps 20 --sessions 5 --vector-sessions 1
```

The rerun will produce new local measurements and should not be expected to reproduce the exact same crossover dimensions on different machines.

## Reproducibility Notes

The Stage 2 archive uses:

- explicit BLAS thread control
- CPU operation, GPU resident kernel-only, and GPU end-to-end timing boundaries
- warmups before timing
- 20 timed repetitions per configuration
- explicit GPU synchronization
- median/IQR summaries
- numerical correctness checks
- archived environment capture and BLAS/threadpool reports

## Data

Key data files:

- `results/stage2/raw/stage2_observations_20260810T043950Z.csv`: final Stage 2 raw observations.
- `results/stage2/processed/aggregate_summary_latest.csv`: median/IQR summaries used for manuscript timings.
- `results/stage2/processed/crossover_stability.json`: five-session crossover estimates.
- `results/stage2/processed/kernel_wins_e2e_loses.csv`: matrix sizes where GPU kernel-only beats CPU while GPU end-to-end loses.
- `results/stage2/environment_latest.json`: environment capture for the final Stage 2 run.
- `results/stage2/processed/blas_numpy_threading.json`: BLAS/threadpool details.

The final Stage 2 archive contains 18,720 raw observations, and all recorded correctness checks passed.

## Paper

The BPHTE26 extended abstract prepared for submission is archived in:

```text
submission/final_with_artifact/extended_abstract.pdf
```

## Citation

Vismay Patel. "CrossOverTutor: Machine-Specific Counterexamples for Teaching CPU-GPU Performance Tradeoffs." BPHTE26 extended abstract, 2026.

