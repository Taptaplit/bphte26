from __future__ import annotations

import html
import json
import math
from pathlib import Path

import pandas as pd


W, H = 920, 560
L, R, T, B = 88, 34, 46, 78


def _scale(vals, lo_px, hi_px, log=False):
    nums = [float(v) for v in vals if pd.notna(v) and float(v) > 0]
    if not nums:
        nums = [1.0, 2.0]
    lo, hi = min(nums), max(nums)
    if lo == hi:
        lo *= 0.8
        hi *= 1.2
    if log:
        lo, hi = math.log10(lo), math.log10(hi)

    def f(v):
        v = max(float(v), 1e-12)
        if log:
            v = math.log10(v)
        return lo_px + (v - lo) * (hi_px - lo_px) / (hi - lo)

    return f


def _svg_base(title):
    return [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{L}" y="28" font-family="Arial" font-size="20">{html.escape(title)}</text>',
        f'<line x1="{L}" y1="{H-B}" x2="{W-R}" y2="{H-B}" stroke="#222"/>',
        f'<line x1="{L}" y1="{T}" x2="{L}" y2="{H-B}" stroke="#222"/>',
    ]


def _poly(points, color, dash=""):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    circles = "\n".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.7" fill="{color}"/>' for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"{d}/>\n{circles}'


def _pdf_line_chart(path: Path, title: str, series: list[tuple[str, list[tuple[float, float]], str]], x_label: str, y_label: str, logx=True, logy=True, bands=None):
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.pdfgen import canvas

    c = canvas.Canvas(str(path), pagesize=landscape(letter))
    width, height = landscape(letter)
    px = lambda x: x * width / W
    py = lambda y: height - y * height / H
    c.setFont("Helvetica", 14)
    c.drawString(px(L), py(28), title)
    c.line(px(L), py(H - B), px(W - R), py(H - B))
    c.line(px(L), py(T), px(L), py(H - B))
    allx = [x for _, pts, _ in series for x, _ in pts]
    ally = [y for _, pts, _ in series for _, y in pts]
    sx = _scale(allx, L, W - R, logx)
    sy = _scale(ally, H - B, T, logy)
    if bands:
        for lo, hi, color in bands:
            c.setFillColorRGB(0.85, 0.85, 0.85)
            c.rect(px(sx(lo)), py(T), px(sx(hi) - sx(lo)), py(H - B) - py(T), fill=1, stroke=0)
    for label, pts, color in series:
        c.setStrokeColor(color)
        last = None
        for x, y in pts:
            p = (px(sx(x)), py(sy(y)))
            if last:
                c.line(last[0], last[1], p[0], p[1])
            c.circle(p[0], p[1], 2.5, fill=1, stroke=0)
            last = p
    c.setFillColorRGB(0, 0, 0)
    c.setFont("Helvetica", 10)
    c.drawString(px(W / 2 - 50), py(H - 20), x_label)
    c.saveState()
    c.translate(px(24), py(H / 2 + 80))
    c.rotate(90)
    c.drawString(0, 0, y_label)
    c.restoreState()
    c.save()


def figure_a_saxpy(agg_csv: Path, svg_path: Path, pdf_path: Path):
    df = pd.read_csv(agg_csv)
    df = df[(df.workload == "vector") & (df.cpu_threads == 8)]
    series_defs = [
        ("CPU operation", "cpu", "cpu_operation", "operation", "#1f77b4"),
        ("GPU kernel-only", "gpu:cupy", "gpu_kernel_only", "kernel", "#2ca02c"),
        ("GPU end-to-end", "gpu:cupy", "gpu_end_to_end", "end_to_end", "#d62728"),
    ]
    series = []
    svg = _svg_base("Figure A. SAXPY timing boundaries")
    xs, ys = [], []
    for label, device, boundary, timing, color in series_defs:
        sub = df[(df.device == device) & (df.timing_boundary == boundary) & (df.timing_type == timing)].sort_values("problem_size")
        pts = [(float(r.problem_size), float(r.median_ms)) for r in sub.itertuples()]
        if not pts:
            continue
        series.append((label, pts, color))
        xs += [p[0] for p in pts]
        ys += [p[1] for p in pts]
    sx = _scale(xs, L, W - R, True)
    sy = _scale(ys, H - B, T, True)
    for i, (label, pts, color) in enumerate(series):
        svg.append(_poly([(sx(x), sy(y)) for x, y in pts], color))
        svg.append(f'<text x="{W-250}" y="{70+i*24}" fill="{color}" font-size="14">{html.escape(label)}</text>')
    svg.append(f'<text x="{W/2-65}" y="{H-18}" font-size="14">vector length</text><text transform="translate(22,{H/2+72}) rotate(-90)" font-size="14">median runtime (ms)</text></svg>')
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    _pdf_line_chart(pdf_path, "Figure A. SAXPY timing boundaries", series, "vector length", "median runtime (ms)")


def figure_b_matmul(agg_csv: Path, stability_json: Path, svg_path: Path, pdf_path: Path):
    df = pd.read_csv(agg_csv)
    sub = df[(df.workload == "matmul") & (df.cpu_threads == 8)]
    cpu = sub[(sub.device == "cpu") & (sub.timing_boundary == "cpu_operation") & (sub.timing_type == "operation")].sort_values("problem_size")
    gpu = sub[(sub.device == "gpu:cupy") & (sub.timing_boundary == "gpu_end_to_end") & (sub.timing_type == "end_to_end")].sort_values("problem_size")
    series = [
        ("CPU operation", [(r.problem_size, r.median_ms) for r in cpu.itertuples()], "#1f77b4"),
        ("GPU end-to-end", [(r.problem_size, r.median_ms) for r in gpu.itertuples()], "#d62728"),
    ]
    stability = json.loads(stability_json.read_text(encoding="utf-8"))
    stat = stability.get("matmul", {}).get("gpu_end_to_end", {})
    band = None
    if stat.get("min") and stat.get("max"):
        band = (stat["min"], stat["max"])
    xs = [x for _, pts, _ in series for x, _ in pts]
    ys = [y for _, pts, _ in series for _, y in pts]
    sx = _scale(xs, L, W - R, True)
    sy = _scale(ys, H - B, T, True)
    svg = _svg_base("Figure B. Matrix multiplication end-to-end crossover")
    if band:
        svg.append(f'<rect x="{sx(band[0]):.1f}" y="{T}" width="{sx(band[1])-sx(band[0]):.1f}" height="{H-B-T}" fill="#ddd" opacity="0.65"/>')
    for i, (label, pts, color) in enumerate(series):
        svg.append(_poly([(sx(x), sy(y)) for x, y in pts], color))
        svg.append(f'<text x="{W-250}" y="{70+i*24}" fill="{color}" font-size="14">{html.escape(label)}</text>')
    if band:
        svg.append(f'<text x="{sx(band[0])+8:.1f}" y="{T+22}" font-size="13">observed crossover range {band[0]:.0f}-{band[1]:.0f}</text>')
    svg.append(f'<text x="{W/2-75}" y="{H-18}" font-size="14">matrix dimension</text><text transform="translate(22,{H/2+72}) rotate(-90)" font-size="14">median runtime (ms)</text></svg>')
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    bands = [(band[0], band[1], "#ddd")] if band else None
    _pdf_line_chart(pdf_path, "Figure B. Matrix multiplication end-to-end crossover", series, "matrix dimension", "median runtime (ms)", bands=bands)


def figure_c_breakdown(overhead_csv: Path, svg_path: Path, pdf_path: Path):
    df = pd.read_csv(overhead_csv)
    colors = {"h2d": "#9467bd", "kernel": "#2ca02c", "d2h": "#ff7f0e"}
    svg = _svg_base("Figure C. GPU end-to-end decomposition")
    max_total = max(df["gpu_end_to_end_ms"].max(), 1)
    x0, gap, bw = 145, 150, 58
    for i, row in enumerate(df.itertuples()):
        x = x0 + i * gap
        bottom = H - B
        for key in ["h2d", "kernel", "d2h"]:
            val = getattr(row, f"{key}_ms")
            height = (val / max_total) * (H - B - T)
            y = bottom - height
            svg.append(f'<rect x="{x}" y="{y:.1f}" width="{bw}" height="{height:.1f}" fill="{colors[key]}"/>')
            bottom = y
        svg.append(f'<text x="{x-20}" y="{H-B+22}" font-size="12">{row.workload} {row.problem_size}</text>')
    for j, key in enumerate(["h2d", "kernel", "d2h"]):
        svg.append(f'<rect x="{W-180}" y="{70+j*24}" width="14" height="14" fill="{colors[key]}"/><text x="{W-160}" y="{82+j*24}" font-size="13">{key}</text>')
    svg.append(f'<text transform="translate(22,{H/2+72}) rotate(-90)" font-size="14">median time (ms)</text></svg>')
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
    c.setFont("Helvetica", 14)
    c.drawString(70, 520, "Figure C. GPU end-to-end decomposition")
    c.setFont("Helvetica", 10)
    y = 490
    for row in df.itertuples():
        c.drawString(70, y, f"{row.workload} {row.problem_size}: H2D {row.h2d_ms:.3f} ms, kernel {row.kernel_ms:.3f} ms, D2H {row.d2h_ms:.3f} ms")
        y -= 18
    c.save()


def figure_d_search(comparison_json: Path, svg_path: Path, pdf_path: Path):
    data = json.loads(comparison_json.read_text(encoding="utf-8"))
    svg = _svg_base("Figure D. Adaptive search vs fixed grid")
    all_sizes = data["adaptive"]["sampled_sizes"] + data["fixed_grid"]["sampled_sizes"] + data["dense_reference"]["sampled_sizes"]
    sx = _scale(all_sizes, L, W - R, True)
    rows = [("adaptive", 145, "#1f77b4"), ("fixed_grid", 245, "#d62728"), ("dense_reference", 345, "#555")]
    for name, y, color in rows:
        svg.append(f'<text x="{L}" y="{y-18}" font-size="14">{name}</text>')
        svg.append(f'<line x1="{L}" y1="{y}" x2="{W-R}" y2="{y}" stroke="#ccc"/>')
        for n in data[name]["sampled_sizes"]:
            svg.append(f'<circle cx="{sx(n):.1f}" cy="{y}" r="5" fill="{color}"/>')
        est = data[name].get("crossover_estimate")
        if est:
            svg.append(f'<line x1="{sx(est):.1f}" y1="{y-18}" x2="{sx(est):.1f}" y2="{y+18}" stroke="{color}" stroke-width="2"/>')
    svg.append(f'<text x="{W/2-75}" y="{H-18}" font-size="14">matrix dimension</text></svg>')
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
    c.setFont("Helvetica", 14)
    c.drawString(70, 520, "Figure D. Adaptive search vs fixed grid")
    c.setFont("Helvetica", 10)
    y = 490
    for name in ["adaptive", "fixed_grid", "dense_reference"]:
        d = data[name]
        c.drawString(70, y, f"{name}: {d['distinct_problem_sizes']} sizes, estimate={d.get('crossover_estimate')}, error={d.get('absolute_error_vs_dense')}")
        y -= 18
    c.save()


def figure_e_distribution(stability_json: Path, svg_path: Path, pdf_path: Path):
    data = json.loads(stability_json.read_text(encoding="utf-8"))
    estimates = data.get("matmul", {}).get("gpu_end_to_end", {}).get("estimates", [])
    svg = _svg_base("Figure E. Matrix crossover estimates across sessions")
    if estimates:
        sx = _scale(range(1, len(estimates) + 1), L, W - R, False)
        sy = _scale(estimates, H - B, T, False)
        for i, est in enumerate(estimates, start=1):
            svg.append(f'<circle cx="{sx(i):.1f}" cy="{sy(est):.1f}" r="6" fill="#1f77b4"/><text x="{sx(i)-8:.1f}" y="{H-B+18}" font-size="12">{i}</text>')
    svg.append(f'<text x="{W/2-45}" y="{H-18}" font-size="14">session</text><text transform="translate(22,{H/2+72}) rotate(-90)" font-size="14">crossover dimension</text></svg>')
    svg_path.write_text("\n".join(svg), encoding="utf-8")
    from reportlab.lib.pagesizes import landscape, letter
    from reportlab.pdfgen import canvas
    c = canvas.Canvas(str(pdf_path), pagesize=landscape(letter))
    c.setFont("Helvetica", 14)
    c.drawString(70, 520, "Figure E. Matrix crossover estimates across sessions")
    c.setFont("Helvetica", 10)
    c.drawString(70, 490, ", ".join(str(x) for x in estimates))
    c.save()

