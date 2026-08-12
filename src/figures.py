from __future__ import annotations

import html
import math
from pathlib import Path

import pandas as pd


WIDTH = 900
HEIGHT = 560
PAD_L = 90
PAD_R = 35
PAD_T = 45
PAD_B = 80


def _scale(values, lo_px, hi_px, log=False):
    vals = [float(v) for v in values if pd.notna(v) and float(v) > 0]
    if not vals:
        return lambda _: lo_px
    lo, hi = min(vals), max(vals)
    if lo == hi:
        lo *= 0.8
        hi *= 1.2
    if log:
        lo, hi = math.log10(lo), math.log10(hi)
    def f(v):
        v = float(v)
        if log:
            v = math.log10(max(v, 1e-12))
        return lo_px + (v - lo) * (hi_px - lo_px) / (hi - lo)
    return f


def _polyline(points, color):
    pts = " ".join(f"{x:.1f},{y:.1f}" for x, y in points)
    return f'<polyline points="{pts}" fill="none" stroke="{color}" stroke-width="3"/>'


def _circles(points, color):
    return "\n".join(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4" fill="{color}"/>' for x, y in points)


def runtime_figure(summary_csv: str | Path, workload: str, out_path: str | Path, crossover: float | None = None, title: str | None = None) -> None:
    df = pd.read_csv(summary_csv)
    rows = df[(df["workload"] == workload) & (df["timing_type"] == "end_to_end")]
    rows = rows[rows["device"].eq("cpu") | rows["device"].astype(str).str.startswith("gpu:")]
    rows = rows.sort_values("problem_size")
    x_scale = _scale(rows["problem_size"], PAD_L, WIDTH - PAD_R, log=True)
    y_scale = _scale(rows["median_ms"], HEIGHT - PAD_B, PAD_T, log=True)
    pieces = [_base(title or f"{workload} runtime")]
    pieces.append(_axes("problem size" if workload == "vector" else "matrix dimension", "median runtime (ms, log)"))
    colors = {"cpu": "#1f77b4", "gpu": "#d62728"}
    for device, label in [("cpu", "CPU"), ("gpu", "GPU end-to-end")]:
        subset = rows[rows["device"].eq(device) if device == "cpu" else rows["device"].astype(str).str.startswith("gpu:")]
        points = [(x_scale(r.problem_size), y_scale(r.median_ms)) for r in subset.itertuples()]
        if points:
            pieces.append(_polyline(points, colors[device]))
            pieces.append(_circles(points, colors[device]))
            pieces.append(f'<text x="{WIDTH - 210}" y="{70 if device == "cpu" else 95}" fill="{colors[device]}" font-size="16">{label}</text>')
    if crossover:
        x = x_scale(crossover)
        pieces.append(f'<line x1="{x:.1f}" y1="{PAD_T}" x2="{x:.1f}" y2="{HEIGHT-PAD_B}" stroke="#222" stroke-dasharray="6 5"/>')
        pieces.append(f'<text x="{x+8:.1f}" y="{PAD_T+25}" font-size="14">crossover ~ {crossover:.1f}</text>')
    pieces.append("</svg>")
    Path(out_path).write_text("\n".join(pieces), encoding="utf-8")


def gpu_breakdown_figure(summary_csv: str | Path, out_path: str | Path, workload: str | None = None) -> None:
    df = pd.read_csv(summary_csv)
    df = df[df["device"].astype(str).str.startswith("gpu:")]
    df = df[df["timing_type"].isin(["h2d", "kernel", "d2h"])]
    if workload:
        df = df[df["workload"] == workload]
    df = df.sort_values(["workload", "problem_size", "timing_type"])
    labels = [f"{r.workload}:{r.problem_size}" for r in df[["workload", "problem_size"]].drop_duplicates().itertuples()]
    totals = []
    for label in labels:
        wl, n = label.split(":")
        vals = df[(df["workload"] == wl) & (df["problem_size"] == int(n))]["median_ms"].sum()
        totals.append(vals)
    y_scale = _scale(totals or [1], HEIGHT - PAD_B, PAD_T, log=False)
    bar_w = max(12, (WIDTH - PAD_L - PAD_R) / max(len(labels), 1) * 0.62)
    colors = {"h2d": "#9467bd", "kernel": "#2ca02c", "d2h": "#ff7f0e"}
    pieces = [_base("GPU end-to-end decomposition"), _axes("configuration", "median time (ms)")]
    for i, label in enumerate(labels):
        wl, n = label.split(":")
        x = PAD_L + (i + 0.5) * (WIDTH - PAD_L - PAD_R) / len(labels)
        bottom = HEIGHT - PAD_B
        for part in ["h2d", "kernel", "d2h"]:
            row = df[(df["workload"] == wl) & (df["problem_size"] == int(n)) & (df["timing_type"] == part)]
            val = float(row["median_ms"].iloc[0]) if not row.empty else 0.0
            top = y_scale(sum(df[(df["workload"] == wl) & (df["problem_size"] == int(n)) & (df["timing_type"].isin(["h2d", "kernel", "d2h"])) & (df["timing_type"].map(lambda p: ["h2d", "kernel", "d2h"].index(p) <= ["h2d", "kernel", "d2h"].index(part)))]["median_ms"]))
            height = max(0, bottom - top)
            pieces.append(f'<rect x="{x-bar_w/2:.1f}" y="{top:.1f}" width="{bar_w:.1f}" height="{height:.1f}" fill="{colors[part]}"/>')
            bottom = top
        pieces.append(f'<text transform="translate({x-6:.1f},{HEIGHT-PAD_B+18}) rotate(55)" font-size="11">{html.escape(label)}</text>')
    for j, part in enumerate(["h2d", "kernel", "d2h"]):
        pieces.append(f'<rect x="{WIDTH-210}" y="{60 + 24*j}" width="14" height="14" fill="{colors[part]}"/><text x="{WIDTH-190}" y="{72 + 24*j}" font-size="14">{part}</text>')
    pieces.append("</svg>")
    Path(out_path).write_text("\n".join(pieces), encoding="utf-8")


def speedup_figure(summary_csv: str | Path, out_path: str | Path) -> None:
    df = pd.read_csv(summary_csv)
    points = []
    for workload in sorted(df["workload"].unique()):
        cpu = df[(df["workload"] == workload) & (df["device"] == "cpu") & (df["timing_type"] == "end_to_end")]
        gpu = df[(df["workload"] == workload) & (df["device"].astype(str).str.startswith("gpu:")) & (df["timing_type"] == "end_to_end")]
        merged = cpu.merge(gpu, on=["workload", "problem_size"], suffixes=("_cpu", "_gpu"))
        for r in merged.itertuples():
            points.append({"workload": workload, "problem_size": r.problem_size, "speedup": r.median_ms_cpu / r.median_ms_gpu})
    if not points:
        Path(out_path).write_text(_base("CPU/GPU speedup") + "\n<text x='90' y='120'>No GPU data available.</text>\n</svg>", encoding="utf-8")
        return
    pdf = pd.DataFrame(points)
    x_scale = _scale(pdf["problem_size"], PAD_L, WIDTH - PAD_R, log=True)
    y_scale = _scale(list(pdf["speedup"]) + [1], HEIGHT - PAD_B, PAD_T, log=True)
    pieces = [_base("CPU runtime / GPU runtime"), _axes("problem size", "speedup (S=1 boundary)")]
    pieces.append(f'<line x1="{PAD_L}" y1="{y_scale(1):.1f}" x2="{WIDTH-PAD_R}" y2="{y_scale(1):.1f}" stroke="#222" stroke-dasharray="5 5"/>')
    for workload, color in [("vector", "#17becf"), ("matmul", "#bcbd22")]:
        subset = pdf[pdf["workload"] == workload].sort_values("problem_size")
        pts = [(x_scale(r.problem_size), y_scale(r.speedup)) for r in subset.itertuples()]
        if pts:
            pieces.append(_polyline(pts, color))
            pieces.append(_circles(pts, color))
    pieces.append("</svg>")
    Path(out_path).write_text("\n".join(pieces), encoding="utf-8")


def _base(title: str) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{HEIGHT}" viewBox="0 0 {WIDTH} {HEIGHT}"><rect width="100%" height="100%" fill="white"/><text x="{PAD_L}" y="28" font-size="22" font-family="Arial">{html.escape(title)}</text>'


def _axes(x_label: str, y_label: str) -> str:
    return "\n".join(
        [
            f'<line x1="{PAD_L}" y1="{HEIGHT-PAD_B}" x2="{WIDTH-PAD_R}" y2="{HEIGHT-PAD_B}" stroke="#333"/>',
            f'<line x1="{PAD_L}" y1="{PAD_T}" x2="{PAD_L}" y2="{HEIGHT-PAD_B}" stroke="#333"/>',
            f'<text x="{WIDTH/2-60:.1f}" y="{HEIGHT-18}" font-size="15">{html.escape(x_label)}</text>',
            f'<text transform="translate(22,{HEIGHT/2+80:.1f}) rotate(-90)" font-size="15">{html.escape(y_label)}</text>',
        ]
    )

