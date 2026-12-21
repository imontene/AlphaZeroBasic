#!/usr/bin/env python3
"""
Generate publication-quality SVG benchmark charts from benchmarks/results.json.
Produces:
  - docs/charts/standard_comparison.svg  (Log-scale time & speedup across all 6 runners)
  - docs/charts/compiled_intensive.svg   (Phase breakdown: Self-Play, Train, Eval for compiled engines)
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS_PATH = ROOT / "benchmarks" / "results.json"
CHARTS_DIR = ROOT / "docs" / "charts"

LABEL_NAMES = {
    "python-pure": "Python (Puro)",
    "python-numpy": "Python (NumPy)",
    "rust": "Rust (--release)",
    "cpp": "C++20 (-O3 IEEE)",
    "cpp-fastmath": "C++20 (-ffast-math)",
    "asm": "x86-64 ASM (SSE2)",
}

COLORS = {
    "python-pure": "#E74C3C",
    "python-numpy": "#F39C12",
    "rust": "#D35400",
    "cpp": "#2980B9",
    "cpp-fastmath": "#1ABC9C",
    "asm": "#8E44AD",
}


def fmt_ms(ms: float) -> str:
    if ms >= 1000.0:
        return f"{ms/1000.0:.2f} s"
    return f"{ms:.1f} ms"


def make_standard_svg(data: dict) -> str:
    W, H = 960, 560
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>',
        '    .bg { fill: #0f172a; }',
        '    .card { fill: #1e293b; rx: 12; }',
        '    .title { font: 700 20px "Segoe UI", Arial, sans-serif; fill: #f8fafc; }',
        '    .sub { font: 400 13px "Segoe UI", Arial, sans-serif; fill: #94a3b8; }',
        '    .sec { font: 700 15px "Segoe UI", Arial, sans-serif; fill: #e2e8f0; }',
        '    .lbl { font: 600 12.5px "Segoe UI", Arial, sans-serif; fill: #e2e8f0; }',
        '    .val { font: 600 12px "Consolas", monospace; fill: #f8fafc; }',
        '    .spd { font: 700 11.5px "Consolas", monospace; fill: #38bdf8; }',
        '    .axis { font: 400 11px "Consolas", monospace; fill: #64748b; }',
        '    .grid { stroke: #334155; stroke-width: 1; stroke-dasharray: 3,3; }',
        '  </style>',
        '</defs>',
        f'<rect class="bg" width="{W}" height="{H}"/>',
        '<text x="32" y="38" class="title">AlphaZeroBasic — Comparativa de Tiempos (Escala Logarítmica)</text>',
        '<text x="32" y="58" class="sub">Carga estándar idéntica · Menor tiempo es mejor · Speedup relativo a Python (Puro)</text>',
    ]

    panels = [
        ("Tic-Tac-Toe (3×3 · 4 iters × 10 partidas × 40 sims)", data["standard"]["ttt"], 78),
        ("Cuatro en Raya / Connect-4 (6×7 · 3 iters × 6 partidas × 30 sims)", data["standard"]["c4"], 320),
    ]

    for title, rows, y0 in panels:
        lines.append(f'<rect x="24" y="{y0}" width="912" height="224" class="card"/>')
        lines.append(f'<text x="42" y="{y0 + 26}" class="sec">{title}</text>')

        base_ms = next(r["total_ms_median"] for r in rows if r["label"] == "python-pure")
        min_log = 1.0   # 10 ms
        max_log = math.ceil(math.log10(max(r["total_ms_median"] for r in rows) * 1.4))
        max_log = max(max_log, 5.0)

        x_left = 195
        bar_w_max = 530

        # Gridlines at powers of 10
        for p in range(int(min_log), int(max_log) + 1):
            frac = (p - min_log) / (max_log - min_log)
            gx = x_left + frac * bar_w_max
            lines.append(f'<line x1="{gx:.1f}" y1="{y0 + 38}" x2="{gx:.1f}" y2="{y0 + 196}" class="grid"/>')
            tick_lbl = f"{10**p}ms" if p < 3 else f"{10**(p-3)}s"
            lines.append(f'<text x="{gx:.1f}" y="{y0 + 212}" text-anchor="middle" class="axis">{tick_lbl}</text>')

        for idx, r in enumerate(rows):
            ry = y0 + 44 + idx * 25
            ms = max(r["total_ms_median"], 10.0)
            frac = max(0.02, min(1.0, (math.log10(ms) - min_log) / (max_log - min_log)))
            bw = frac * bar_w_max
            color = COLORS.get(r["label"], "#64748b")
            speedup = base_ms / r["total_ms_median"]
            lbl = LABEL_NAMES.get(r["label"], r["label"])

            lines.append(f'<text x="{x_left - 10}" y="{ry + 14}" text-anchor="end" class="lbl">{lbl}</text>')
            lines.append(f'<rect x="{x_left}" y="{ry}" width="{bw:.1f}" height="18" rx="4" fill="{color}"/>')
            lines.append(f'<text x="{x_left + bw + 8:.1f}" y="{ry + 13}" class="val">{fmt_ms(r["total_ms_median"])}</text>')
            lines.append(f'<text x="916" y="{ry + 13}" text-anchor="end" class="spd">{speedup:,.1f}×</text>')

    lines.append('</svg>')
    return "\n".join(lines)


def make_intensive_svg(data: dict) -> str:
    W, H = 960, 480
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>',
        '    .bg { fill: #0f172a; }',
        '    .card { fill: #1e293b; rx: 12; }',
        '    .title { font: 700 20px "Segoe UI", Arial, sans-serif; fill: #f8fafc; }',
        '    .sub { font: 400 13px "Segoe UI", Arial, sans-serif; fill: #94a3b8; }',
        '    .sec { font: 700 15px "Segoe UI", Arial, sans-serif; fill: #e2e8f0; }',
        '    .lbl { font: 600 12.5px "Segoe UI", Arial, sans-serif; fill: #e2e8f0; }',
        '    .val { font: 600 12px "Consolas", monospace; fill: #f8fafc; }',
        '    .leg { font: 600 12px "Segoe UI", Arial, sans-serif; fill: #cbd5e1; }',
        '  </style>',
        '</defs>',
        f'<rect class="bg" width="{W}" height="{H}"/>',
        '<text x="32" y="38" class="title">Carga Intensiva — Desglose por Fase (Lenguajes Compilados)</text>',
        '<text x="32" y="58" class="sub">Escala lineal (ms) · Self-Play (MCTS) + Entrenamiento (SGD) + Evaluación Arena</text>',
        # Legend
        '<rect x="610" y="28" width="14" height="14" rx="3" fill="#3b82f6"/>',
        '<text x="630" y="40" class="leg">Self-Play (MCTS)</text>',
        '<rect x="750" y="28" width="14" height="14" rx="3" fill="#10b981"/>',
        '<text x="770" y="40" class="leg">Entrenamiento</text>',
        '<rect x="868" y="28" width="14" height="14" rx="3" fill="#f59e0b"/>',
        '<text x="888" y="40" class="leg">Eval</text>',
    ]

    panels = [
        ("Tic-Tac-Toe Intensivo (10 iters × 30 partidas × 80 sims · 40 eval)", data["intensive"]["ttt"], 78),
        ("Connect-4 Intensivo (8 iters × 15 partidas × 60 sims · 20 eval)", data["intensive"]["c4"], 276),
    ]

    for title, rows, y0 in panels:
        lines.append(f'<rect x="24" y="{y0}" width="912" height="184" class="card"/>')
        lines.append(f'<text x="42" y="{y0 + 26}" class="sec">{title}</text>')

        max_ms = max(r["total_ms_median"] for r in rows)
        x_left = 195
        bar_w_max = 560

        for idx, r in enumerate(rows):
            ry = y0 + 44 + idx * 32
            sp_w = (r["selfplay_ms_median"] / max_ms) * bar_w_max
            tr_w = (r["train_ms_median"] / max_ms) * bar_w_max
            ev_w = (r["eval_ms_median"] / max_ms) * bar_w_max
            lbl = LABEL_NAMES.get(r["label"], r["label"])

            lines.append(f'<text x="{x_left - 10}" y="{ry + 16}" text-anchor="end" class="lbl">{lbl}</text>')
            lines.append(f'<rect x="{x_left:.1f}" y="{ry}" width="{sp_w:.1f}" height="22" rx="3" fill="#3b82f6"/>')
            lines.append(f'<rect x="{x_left + sp_w:.1f}" y="{ry}" width="{tr_w:.1f}" height="22" rx="3" fill="#10b981"/>')
            lines.append(f'<rect x="{x_left + sp_w + tr_w:.1f}" y="{ry}" width="{max(ev_w, 2.0):.1f}" height="22" rx="3" fill="#f59e0b"/>')
            tot_x = x_left + sp_w + tr_w + max(ev_w, 2.0) + 10
            lines.append(f'<text x="{tot_x:.1f}" y="{ry + 15}" class="val">{fmt_ms(r["total_ms_median"])} ({r["sims_per_sec_median"]:,.0f} sim/s)</text>')

    lines.append('</svg>')
    return "\n".join(lines)


def main():
    with open(RESULTS_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    std_svg = make_standard_svg(data)
    int_svg = make_intensive_svg(data)

    (CHARTS_DIR / "standard_comparison.svg").write_text(std_svg, encoding="utf-8")
    (CHARTS_DIR / "compiled_intensive.svg").write_text(int_svg, encoding="utf-8")
    print("Generated SVG charts in", CHARTS_DIR)


if __name__ == "__main__":
    main()
