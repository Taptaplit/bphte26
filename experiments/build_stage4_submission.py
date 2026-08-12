from __future__ import annotations

import html
import json
import math
import shutil
from pathlib import Path

import pandas as pd
from svglib.svglib import svg2rlg
from reportlab.graphics import renderPDF


ROOT = Path(__file__).resolve().parents[1]
TEMPLATE = ROOT / "paper" / "template" / "JOCSE_LaTeX_Template" / "JOCSE_LaTeX_Template"
SOURCE = ROOT / "submission" / "source"
FINAL = ROOT / "submission" / "final"
FIGURES = SOURCE / "figures"


def tex_escape(text: str) -> str:
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("&", r"\&")
        .replace("%", r"\%")
        .replace("$", r"\$")
        .replace("#", r"\#")
        .replace("_", r"\_")
        .replace("{", r"\{")
        .replace("}", r"\}")
        .replace("~", r"\textasciitilde{}")
        .replace("^", r"\textasciicircum{}")
    )


def load_primary_matrix() -> pd.DataFrame:
    summary = pd.read_csv(ROOT / "results" / "stage2" / "processed" / "aggregate_summary_latest.csv")
    rows = summary[
        (summary["workload"] == "matmul")
        & (summary["cpu_threads"] == 8)
        & (
            ((summary["device"] == "cpu") & (summary["timing_type"] == "operation"))
            | ((summary["device"] == "gpu:cupy") & (summary["timing_type"].isin(["kernel", "end_to_end"])))
        )
    ].copy()
    pivot = rows.pivot_table(
        index="problem_size",
        columns=["timing_boundary", "timing_type"],
        values="median_ms",
        aggfunc="median",
    )
    out = pd.DataFrame(
        {
            "n": pivot.index.astype(int),
            "cpu": pivot[("cpu_operation", "operation")],
            "kernel": pivot[("gpu_kernel_only", "kernel")],
            "e2e": pivot[("gpu_end_to_end", "end_to_end")],
        }
    ).dropna()
    return out.sort_values("n").reset_index(drop=True)


def polyline(points: list[tuple[float, float]], color: str) -> str:
    p = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{p}" fill="none" stroke="{color}" stroke-width="2.4" stroke-linejoin="round" stroke-linecap="round"/>'


def make_matrix_figure() -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    data = load_primary_matrix()
    width, height = 460, 315
    left, right, top, bottom = 58, 16, 18, 52
    plot_w = width - left - right
    plot_h = height - top - bottom
    xmin, xmax = math.log10(32), math.log10(2048)
    ymin, ymax = math.log10(0.01), math.log10(120)

    def sx(n: float) -> float:
        return left + (math.log10(n) - xmin) / (xmax - xmin) * plot_w

    def sy(ms: float) -> float:
        return top + (ymax - math.log10(ms)) / (ymax - ymin) * plot_h

    cpu = [(sx(r.n), sy(r.cpu)) for r in data.itertuples()]
    kernel = [(sx(r.n), sy(r.kernel)) for r in data.itertuples()]
    e2e = [(sx(r.n), sy(r.e2e)) for r in data.itertuples()]
    shade_x1, shade_x2 = sx(1020), sx(1208)
    kernel_zone_x1, kernel_zone_x2 = sx(352), sx(1384)

    svg = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<rect x="{kernel_zone_x1:.1f}" y="{top}" width="{kernel_zone_x2-kernel_zone_x1:.1f}" height="{plot_h}" fill="#f2f2f2"/>',
        f'<rect x="{shade_x1:.1f}" y="{top}" width="{shade_x2-shade_x1:.1f}" height="{plot_h}" fill="#f8d7da" opacity="0.65"/>',
    ]

    for val in [0.01, 0.1, 1, 10, 100]:
        y = sy(val)
        svg.append(f'<line x1="{left}" y1="{y:.1f}" x2="{width-right}" y2="{y:.1f}" stroke="#dddddd" stroke-width="0.8"/>')
        svg.append(f'<text x="{left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="10">{val:g}</text>')
    for val in [32, 64, 128, 256, 512, 1024, 2048]:
        x = sx(val)
        svg.append(f'<line x1="{x:.1f}" y1="{top}" x2="{x:.1f}" y2="{top+plot_h}" stroke="#eeeeee" stroke-width="0.8"/>')
        svg.append(f'<text x="{x:.1f}" y="{top+plot_h+18}" text-anchor="middle" font-family="Arial" font-size="10">{val}</text>')

    svg.extend(
        [
            f'<line x1="{left}" y1="{top}" x2="{left}" y2="{top+plot_h}" stroke="#333333" stroke-width="1"/>',
            f'<line x1="{left}" y1="{top+plot_h}" x2="{width-right}" y2="{top+plot_h}" stroke="#333333" stroke-width="1"/>',
            polyline(cpu, "#222222"),
            polyline(kernel, "#1f77b4"),
            polyline(e2e, "#d62728"),
            '<text x="132" y="34" font-family="Arial" font-size="10" fill="#555555">kernel faster, E2E slower</text>',
            '<text x="322" y="34" font-family="Arial" font-size="10" fill="#8a1f2d">E2E crossover band</text>',
            '<text x="210" y="306" font-family="Arial" font-size="11">matrix dimension n</text>',
            '<text transform="translate(13,187) rotate(-90)" font-family="Arial" font-size="11">median runtime (ms, log scale)</text>',
            '<line x1="304" y1="251" x2="326" y2="251" stroke="#222222" stroke-width="2.4"/>',
            '<text x="332" y="255" font-family="Arial" font-size="10">CPU, 8 threads</text>',
            '<line x1="304" y1="267" x2="326" y2="267" stroke="#1f77b4" stroke-width="2.4"/>',
            '<text x="332" y="271" font-family="Arial" font-size="10">GPU kernel only</text>',
            '<line x1="304" y1="283" x2="326" y2="283" stroke="#d62728" stroke-width="2.4"/>',
            '<text x="332" y="287" font-family="Arial" font-size="10">GPU end-to-end</text>',
            "</svg>",
        ]
    )
    svg_path = FIGURES / "matrix_timing_boundaries.svg"
    pdf_path = FIGURES / "matrix_timing_boundaries.pdf"
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    drawing = svg2rlg(str(svg_path))
    renderPDF.drawToFile(drawing, str(pdf_path))


def write_latex() -> None:
    SOURCE.mkdir(parents=True, exist_ok=True)
    FINAL.mkdir(parents=True, exist_ok=True)
    (SOURCE / "figures").mkdir(parents=True, exist_ok=True)
    for name in [
        "jocseart.cls",
        "ACM-Reference-Format.bst",
        "ACM-Reference-Format.bbx",
        "ACM-Reference-Format.cbx",
        "ACM-Reference-Format.dbx",
    ]:
        shutil.copy2(TEMPLATE / name, SOURCE / name)

    main = r"""\documentclass[jocse]{jocseart}

\usepackage{booktabs}
\usepackage{graphicx}
\usepackage{amsmath}
\usepackage{balance}
\usepackage{url}

\setcopyright{jocsecopyright}
\jocseDOI{10.22369/issn.2153-4136/x/x/x }

\pagestyle{plain}
\pagenumbering{gobble}

\begin{document}

\title{STUDENT PAPER: CrossOverTutor: Machine-Specific Counterexamples for Teaching CPU-GPU Performance Tradeoffs}

\author{Vismay Patel}
\affiliation{John P. Stevens High School, Edison, New Jersey, USA}

\begin{abstract}
CrossOverTutor is a prototype instructional tool for testing a simplified HPC performance assumption: that a faster GPU kernel automatically means a faster application. Learners make a prediction, then the tool searches their CPU--GPU system for a measured boundary. On an Intel i7-11850H laptop with an NVIDIA T1200 GPU, dense matrix multiplication produced a counterexample: at $n=1120$, resident GPU computation required 17.274 ms versus 23.383 ms on CPU, but GPU end-to-end execution including transfers required 31.279 ms. Across five controlled sessions, the GPU end-to-end crossover appeared between $n=1020$ and $n=1208$ (median 1128). This is a technical evaluation of an instructional artifact, not a human-subject learning study.
\end{abstract}

\keywords{HPC education, GPU computing, performance modeling, reproducibility, prediction-observation-explanation}

\maketitle

\input{jocse-body}

\balance

\bibliographystyle{ACM-Reference-Format}
\bibliography{references}

\end{document}
"""

    body = r"""\section{Motivation}

Introductory performance reasoning can involve simplified rules that learners can test against measured systems. CrossOverTutor turns those rules into testable predictions. The prototype targets two claims: ``GPUs are always faster'' and ``a faster GPU kernel makes the application faster.'' The intended use is a short lab in which learners predict a crossover, run the local search, and explain why the measured boundary differs across timing definitions.

The design is related to benchmark-based HPC teaching environments and reproducible training materials \cite{raoofy2024beast,reid2024hpc}. Its instructional structure follows prediction-observation-explanation: students first commit to an expectation, then reconcile it with measured evidence \cite{white1992probing}. The technical novelty is automated discovery of local counterexamples that distinguish resident device work from full offload cost. This complements performance models such as Roofline that emphasize workload-dependent hardware performance limits \cite{williams2009roofline}.

\section{Method}

For each problem size $n$, CrossOverTutor measures $D(n)=T_{\mathrm{GPU}}(n)-T_{\mathrm{CPU}}(n)$ and searches for sign changes. Dense matrix multiplication and SAXPY expose different compute-to-transfer ratios. Timings separate CPU operation time, GPU kernel-only time on resident arrays, and GPU end-to-end time including host-to-device and device-to-host transfers.

Experiments used Windows 11, Python 3.12.13, NumPy 2.5.2 with scipy-openblas 0.3.34.0.0, CuPy 14.1.1, an Intel Core i7-11850H CPU, 32 GB RAM, and an NVIDIA T1200 Laptop GPU. The primary CPU condition used 8 BLAS threads. Each configuration used warmups, 20 repetitions, CUDA synchronization, median/IQR summaries, and numerical validation. The Stage 2 archive contains 18,720 raw observations, all correct.

\section{Results}

\begin{figure}[t]
\centering
\includegraphics[width=\linewidth,height=1.65in,keepaspectratio]{figures/matrix_timing_boundaries.pdf}
\caption{Dense matrix multiplication timing boundaries. The gray region marks measured sizes where the GPU kernel is faster than CPU but GPU end-to-end remains slower; the red band marks the five-session end-to-end crossover range.}
\label{fig:matrix}
\end{figure}

Figure~\ref{fig:matrix} shows why timing-boundary language matters. Across five adaptive-search sessions, dense matrix multiplication had a GPU end-to-end crossover range of $n=1020$--$1208$ (median 1128, coefficient of variation 0.074). The resident GPU kernel-only boundary was much lower but noisier (median 342, coefficient of variation 0.324). At $n=1120$, CPU operation time was 23.383 ms, GPU kernel-only time was 17.274 ms, and GPU end-to-end time was 31.279 ms. Thus, the resident GPU computation required about 0.739 times the CPU runtime, while the full GPU path required 1.34 times the CPU runtime.

The prototype found 27 dense-matrix sizes from $n=352$ to $n=1384$ where the GPU kernel beat CPU but GPU end-to-end remained slower. The same experiment can therefore support or refute a learner's claim depending on whether the learner means device computation or application-level offload. SAXPY produced the complementary case: no crossover was observed within the tested SAXPY range.

\section{Educational Use and Limits}

The classroom assessment artifact can be a short explanation of whether the prediction was falsified and which timing boundary made the difference. This abstract does not claim measured learning gains; that requires a later learner study.

The evaluation also showed that CPU BLAS thread count materially affects measured crossover locations, reinforcing the need to define the software execution environment in instructional performance experiments.

The technical evaluation is intentionally modest: one laptop, one CUDA GPU, and background-load-prone Windows measurements. This reflects the noisy, consumer-grade hardware environment in which students may actually run the tool. Library heuristics also made some matrix timings nonmonotonic. Code, raw measurements, processed results, environment captures, and reproduction scripts are available at \url{https://github.com/Taptaplit/bphte26}.
"""

    bib = r"""@article{raoofy2024beast,
  author = {Raoofy, Amir and Elis, Bengisu and Bode, Vincent and Chung, Minh Thanh and Breiter, Sergej and Schlemon, Maron and Herr, Dennis-Florian and Fuerlinger, Karl and Schulz, Martin and Weidendorfer, Josef},
  title = {{BEAST Lab}: A Practical Course on Experimental Evaluation of Diverse Modern {HPC} Architectures and Accelerators},
  journal = {The Journal of Computational Science Education},
  year = {2024},
  volume = {15},
  number = {1},
  pages = {23--31},
  doi = {10.22369/issn.2153-4136/15/1/5}
}

@article{reid2024hpc,
  author = {Reid, Andrew and Cais, Alan and Keller, Trevor and Purwanto, Wirawan and Rasel, Annajiat Alim},
  title = {{HPC} Carpentry: A Scalable, Peer-reviewed Training Program to Democratize {HPC} Access},
  journal = {The Journal of Computational Science Education},
  year = {2024},
  volume = {15},
  number = {1},
  pages = {32--34},
  doi = {10.22369/issn.2153-4136/15/1/6}
}

@book{white1992probing,
  author = {White, Richard T. and Gunstone, Richard F.},
  title = {Probing Understanding},
  publisher = {Falmer Press},
  address = {London},
  year = {1992},
  isbn = {9780750700481}
}

@article{williams2009roofline,
  author = {Williams, Samuel and Waterman, Andrew and Patterson, David},
  title = {Roofline: An Insightful Visual Performance Model for Multicore Architectures},
  journal = {Communications of the ACM},
  year = {2009},
  volume = {52},
  number = {4},
  pages = {65--76},
  doi = {10.1145/1498765.1498785}
}
"""

    (SOURCE / "extended_abstract.tex").write_text(main, encoding="utf-8")
    (SOURCE / "jocse-body.tex").write_text(body, encoding="utf-8")
    (SOURCE / "references.bib").write_text(bib, encoding="utf-8")
    shutil.copy2(SOURCE / "extended_abstract.tex", FINAL / "extended_abstract.tex")
    shutil.copy2(SOURCE / "references.bib", FINAL / "references.bib")


def write_manifest() -> None:
    stability = json.loads((ROOT / "results" / "stage2" / "processed" / "crossover_stability.json").read_text())
    matrix = load_primary_matrix()
    n1120 = matrix[matrix["n"] == 1120].iloc[0]
    raw = pd.read_csv(ROOT / "results" / "stage2" / "raw" / "stage2_observations_20260810T043950Z.csv")
    case_rows = pd.read_csv(ROOT / "results" / "stage2" / "processed" / "kernel_wins_e2e_loses.csv")
    manifest = {
        "generated_from": "frozen Stage 2/3 artifacts; no new benchmark rows",
        "official_template": "JOCSE_LaTeX_Template, revised November 2024 per JOCSE submission page",
        "raw_rows": int(len(raw)),
        "all_correct": bool(raw["correct"].all()),
        "n1120_ms": {
            "cpu": round(float(n1120["cpu"]), 6),
            "gpu_kernel_only": round(float(n1120["kernel"]), 6),
            "gpu_end_to_end": round(float(n1120["e2e"]), 6),
            "kernel_over_cpu_ratio": round(float(n1120["kernel"] / n1120["cpu"]), 6),
            "e2e_over_cpu_ratio": round(float(n1120["e2e"] / n1120["cpu"]), 6),
        },
        "end_to_end_crossover": stability["matmul"]["gpu_end_to_end"],
        "kernel_only_crossover": stability["matmul"]["gpu_kernel_only"],
        "kernel_wins_e2e_loses": {
            "count": int(len(case_rows)),
            "min_n": int(case_rows["problem_size"].min()),
            "max_n": int(case_rows["problem_size"].max()),
        },
        "submission_files": [
            "submission/final/extended_abstract.pdf",
            "submission/final/extended_abstract.tex",
            "submission/final/references.bib",
            "submission/final/manuscript_figure.pdf",
            "submission/source/extended_abstract.tex",
            "submission/source/jocse-body.tex",
            "submission/source/references.bib",
            "submission/source/jocseart.cls",
            "submission/source/ACM-Reference-Format.bst",
        ],
    }
    (FINAL / "stage4_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")


def main() -> None:
    make_matrix_figure()
    write_latex()
    shutil.copy2(FIGURES / "matrix_timing_boundaries.pdf", FINAL / "manuscript_figure.pdf")
    shutil.copy2(FIGURES / "matrix_timing_boundaries.svg", FINAL / "manuscript_figure.svg")
    write_manifest()
    print(f"Wrote {SOURCE}")
    print(f"Wrote {FINAL}")


if __name__ == "__main__":
    main()
