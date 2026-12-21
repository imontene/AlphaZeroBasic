#!/usr/bin/env python3
"""
Generate 4 publication-grade SVG line charts (one chart per parameter, ALL 6 languages
on the same chart, dual panels: Tic-Tac-Toe 8 iters + Connect-4 6 iters):
  1. docs/charts/curve_policy_loss.svg  — Policy Cross-Entropy Loss per iteration
  2. docs/charts/curve_value_loss.svg   — Value MSE Loss per iteration
  3. docs/charts/curve_iter_time.svg    — Iteration wall time (ms, log scale)
  4. docs/charts/curve_throughput.svg   — MCTS Self-Play throughput (sims/s, log scale)
"""

import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CURVES_PATH = ROOT / "benchmarks" / "curves.json"
CHARTS_DIR = ROOT / "docs" / "charts"

STYLES = {
    "python-pure": {
        "name": "Python (Puro)",
        "color": "#ef4444",
        "width": 3.0,
        "dash": "",
        "marker": "circle",
    },
    "python-numpy": {
        "name": "Python (NumPy)",
        "color": "#f59e0b",
        "width": 2.2,
        "dash": "6,3",
        "marker": "square",
    },
    "rust": {
        "name": "Rust (--release)",
        "color": "#fb923c",
        "width": 3.4,
        "dash": "",
        "marker": "diamond",
    },
    "cpp": {
        "name": "C++20 (-O3 IEEE)",
        "color": "#38bdf8",
        "width": 2.6,
        "dash": "7,3",
        "marker": "triangle",
    },
    "cpp-fastmath": {
        "name": "C++20 (-ffast-math)",
        "color": "#2dd4bf",
        "width": 2.2,
        "dash": "3,3",
        "marker": "ring",
    },
    "asm": {
        "name": "x86-64 ASM (SSE2)",
        "color": "#c084fc",
        "width": 2.0,
        "dash": "2,2",
        "marker": "cross",
    },
}

ORDER = ["python-pure", "python-numpy", "rust", "cpp", "cpp-fastmath", "asm"]


def draw_marker(kind: str, x: float, y: float, color: str) -> str:
    if kind == "circle":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.0" fill="{color}" stroke="#0f172a" stroke-width="1"/>'
    if kind == "square":
        return f'<rect x="{x-3.3:.1f}" y="{y-3.3:.1f}" width="6.6" height="6.6" fill="{color}" stroke="#0f172a" stroke-width="1"/>'
    if kind == "diamond":
        pts = f"{x:.1f},{y-4.6:.1f} {x+4.6:.1f},{y:.1f} {x:.1f},{y+4.6:.1f} {x-4.6:.1f},{y:.1f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#0f172a" stroke-width="1"/>'
    if kind == "triangle":
        pts = f"{x:.1f},{y-4.5:.1f} {x+4.2:.1f},{y+3.5:.1f} {x-4.2:.1f},{y+3.5:.1f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#0f172a" stroke-width="1"/>'
    if kind == "ring":
        return f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.2" fill="#0f172a" stroke="{color}" stroke-width="2"/>'
    # cross
    return (
        f'<g stroke="{color}" stroke-width="2.1" stroke-linecap="round">'
        f'<line x1="{x-3.5:.1f}" y1="{y-3.5:.1f}" x2="{x+3.5:.1f}" y2="{y+3.5:.1f}"/>'
        f'<line x1="{x+3.5:.1f}" y1="{y-3.5:.1f}" x2="{x-3.5:.1f}" y2="{y+3.5:.1f}"/>'
        f'</g>'
    )


def fmt_tick(val: float, metric: str, log_scale: bool) -> str:
    if metric == "iter_ms":
        if val >= 1000:
            return f"{val/1000:.0f} s"
        return f"{val:.0f} ms"
    if metric == "sims_per_sec":
        if val >= 1_000_000:
            return f"{val/1_000_000:.0f}M"
        if val >= 1000:
            return f"{val/1000:.0f}k"
        return f"{val:.0f}"
    return f"{val:.2f}"


def make_curve_svg(data: dict, metric: str, title: str, subtitle: str,
                   y_label: str, log_scale: bool, footnote: str = "") -> str:
    W, H = 960, 445
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        '<defs>',
        '  <style>',
        '    .bg { fill: #0f172a; }',
        '    .card { fill: #1e293b; rx: 10; }',
        '    .title { font: 700 18.5px "Segoe UI", Arial, sans-serif; fill: #f8fafc; }',
        '    .sub { font: 400 12px "Segoe UI", Arial, sans-serif; fill: #94a3b8; }',
        '    .sec { font: 700 13.5px "Segoe UI", Arial, sans-serif; fill: #e2e8f0; }',
        '    .leg { font: 600 11.5px "Segoe UI", Arial, sans-serif; fill: #e2e8f0; }',
        '    .axis { font: 400 10.5px "Consolas", monospace; fill: #94a3b8; }',
        '    .axlbl { font: 600 11px "Segoe UI", Arial, sans-serif; fill: #cbd5e1; }',
        '    .note { font: 400 10.8px "Segoe UI", Arial, sans-serif; fill: #94a3b8; }',
        '    .grid { stroke: #334155; stroke-width: 1; stroke-dasharray: 3,3; }',
        '    .axline { stroke: #475569; stroke-width: 1.2; }',
        '  </style>',
        '</defs>',
        f'<rect class="bg" width="{W}" height="{H}"/>',
        f'<text x="28" y="32" class="title">{title}</text>',
        f'<text x="28" y="50" class="sub">{subtitle}</text>',
    ]

    # Top legend (all 6 languages in one neat row)
    lx = 28
    ly = 74
    col_widths = [132, 142, 146, 154, 172, 160]
    for idx, key in enumerate(ORDER):
        st = STYLES[key]
        dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
        lines.append(
            f'<line x1="{lx}" y1="{ly}" x2="{lx + 22}" y2="{ly}" '
            f'stroke="{st["color"]}" stroke-width="{st["width"]}"{dash_attr}/>'
        )
        lines.append(draw_marker(st["marker"], lx + 11, ly, st["color"]))
        lines.append(f'<text x="{lx + 28}" y="{ly + 4}" class="leg">{st["name"]}</text>')
        lx += col_widths[idx]

    panels = [
        ("Tic-Tac-Toe (3×3 · 8 iteraciones)", data["ttt"], 24, 444),
        ("Cuatro en Raya / Connect-4 (6×7 · 6 iteraciones)", data["c4"], 492, 444),
    ]

    py0 = 92
    ph = 316

    for ptitle, series_list, px0, pw in panels:
        lines.append(f'<rect x="{px0}" y="{py0}" width="{pw}" height="{ph}" class="card"/>')
        lines.append(f'<text x="{px0 + 16}" y="{py0 + 24}" class="sec">{ptitle}</text>')

        plot_x = px0 + 62
        plot_y = py0 + 40
        plot_w = pw - 82
        plot_h = ph - 82

        # Collect all Y values
        all_vals = [
            pt[metric]
            for s in series_list
            for pt in s["iters"]
            if pt[metric] > 0 or not log_scale
        ]
        n_iters = len(series_list[0]["iters"])

        if log_scale:
            y_min_p = math.floor(math.log10(min(all_vals)))
            y_max_p = math.ceil(math.log10(max(all_vals)))
            if y_max_p <= y_min_p:
                y_max_p = y_min_p + 1
            ticks = [10 ** p for p in range(y_min_p, y_max_p + 1)]

            def y_map(v):
                lv = math.log10(max(v, 10 ** y_min_p))
                frac = (lv - y_min_p) / (y_max_p - y_min_p)
                return plot_y + plot_h * (1.0 - frac)
        else:
            vmin = min(all_vals)
            vmax = max(all_vals)
            pad = max((vmax - vmin) * 0.12, 0.05)
            lo = max(0.0, math.floor((vmin - pad) * 10) / 10.0)
            hi = math.ceil((vmax + pad) * 10) / 10.0
            if hi <= lo:
                hi = lo + 0.5
            n_ticks = 5
            ticks = [lo + (hi - lo) * i / (n_ticks - 1) for i in range(n_ticks)]

            def y_map(v):
                frac = (v - lo) / (hi - lo)
                return plot_y + plot_h * (1.0 - frac)

        def x_map(it_idx):
            if n_iters == 1:
                return plot_x + plot_w * 0.5
            return plot_x + plot_w * (it_idx / (n_iters - 1))

        # Horizontal grid & Y ticks
        for tv in ticks:
            gy = y_map(tv)
            lines.append(f'<line x1="{plot_x}" y1="{gy:.1f}" x2="{plot_x + plot_w}" y2="{gy:.1f}" class="grid"/>')
            lines.append(f'<text x="{plot_x - 8}" y="{gy + 3.5:.1f}" text-anchor="end" class="axis">{fmt_tick(tv, metric, log_scale)}</text>')

        # Vertical grid & X ticks (1..n_iters)
        for i in range(n_iters):
            gx = x_map(i)
            lines.append(f'<line x1="{gx:.1f}" y1="{plot_y}" x2="{gx:.1f}" y2="{plot_y + plot_h}" class="grid"/>')
            lines.append(f'<text x="{gx:.1f}" y="{plot_y + plot_h + 16}" text-anchor="middle" class="axis">{i + 1}</text>')

        # Axes borders
        lines.append(f'<line x1="{plot_x}" y1="{plot_y}" x2="{plot_x}" y2="{plot_y + plot_h}" class="axline"/>')
        lines.append(f'<line x1="{plot_x}" y1="{plot_y + plot_h}" x2="{plot_x + plot_w}" y2="{plot_y + plot_h}" class="axline"/>')
        lines.append(f'<text x="{plot_x + plot_w/2:.1f}" y="{plot_y + plot_h + 33}" text-anchor="middle" class="axlbl">Iteración de entrenamiento</text>')
        lines.append(
            f'<text x="{px0 + 16}" y="{plot_y + plot_h/2:.1f}" text-anchor="middle" '
            f'transform="rotate(-90 {px0 + 16} {plot_y + plot_h/2:.1f})" class="axlbl">{y_label}</text>'
        )

        # Plot series in consistent order
        by_label = {s["label"]: s["iters"] for s in series_list}
        for key in ORDER:
            if key not in by_label:
                continue
            st = STYLES[key]
            pts = [(x_map(i), y_map(pt[metric])) for i, pt in enumerate(by_label[key])]
            poly = " ".join(f"{x:.1f},{y:.1f}" for x, y in pts)
            dash_attr = f' stroke-dasharray="{st["dash"]}"' if st["dash"] else ""
            lines.append(
                f'<polyline fill="none" stroke="{st["color"]}" stroke-width="{st["width"]}" '
                f'stroke-linejoin="round" stroke-linecap="round"{dash_attr} points="{poly}"/>'
            )
            for x, y in pts:
                lines.append(draw_marker(st["marker"], x, y, st["color"]))

    if footnote:
        lines.append(f'<text x="28" y="{H - 13}" class="note">{footnote}</text>')

    lines.append('</svg>')
    return "\n".join(lines)


def main():
    with open(CURVES_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)

    CHARTS_DIR.mkdir(parents=True, exist_ok=True)

    charts = [
        (
            "curve_policy_loss.svg",
            "policy_loss",
            "Curva de Pérdida de Política (Cross-Entropy) por Iteración",
            "Evolución de la entropía cruzada frente a la distribución MCTS · Todos los lenguajes en una sola gráfica",
            "Pérdida de política",
            False,
            "Nota de paridad: las 6 implementaciones (Python Puro, NumPy, Rust, C++20 IEEE, C++20 -ffast-math y ASM) se superponen exactamente a 4 decimales.",
        ),
        (
            "curve_value_loss.svg",
            "value_loss",
            "Curva de Pérdida de Valor (MSE) por Iteración",
            "Error cuadrático medio entre la predicción v(s) y el resultado z · Todos los lenguajes en una sola gráfica",
            "Pérdida de valor (MSE)",
            False,
            "Nota de paridad: la superposición exacta de los 6 marcadores demuestra idéntica dinámica de aprendizaje en todos los lenguajes.",
        ),
        (
            "curve_iter_time.svg",
            "iter_ms",
            "Tiempo Total por Iteración (Self-Play + Entrenamiento)",
            "Escala logarítmica (ms) · Crecimiento del coste al llenarse el replay buffer · Menor es mejor",
            "Tiempo por iteración (ms)",
            True,
            "Escala logarítmica: cada iteración suma auto-juego MCTS y entrenamiento SGD sobre todo el buffer acumulado hasta ese momento.",
        ),
        (
            "curve_throughput.svg",
            "sims_per_sec",
            "Rendimiento de Búsqueda MCTS por Iteración (Simulaciones / segundo)",
            "Escala logarítmica (sim/s) · Estabilidad del throughput durante el auto-juego · Mayor es mejor",
            "Simulaciones / segundo",
            True,
            "Mediana de 9 corridas tras calentamiento para compilados (3 para NumPy); ASM SSE2 y C++20 (-ffast-math) lideran de forma sostenida.",
        ),
    ]

    for fname, metric, title, sub, ylabel, is_log, fnote in charts:
        svg = make_curve_svg(data, metric, title, sub, ylabel, is_log, fnote)
        (CHARTS_DIR / fname).write_text(svg, encoding="utf-8")
        print("Generated", CHARTS_DIR / fname)


if __name__ == "__main__":
    main()
