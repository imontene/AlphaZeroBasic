#!/usr/bin/env python3
"""
Generate 4 geometric SVG chapter-opener illustrations for mdrender's `popular_science` theme.
No text elements (avoiding system font mismatch per ESPECIFICACION_TEMAS.md §7.5),
all focal geometry centered away from bleed/crop edges, palette harmonized with
accent (#0e7c7b) and accent-secondary (#e4572e) on deep slate dark background.
"""

from pathlib import Path
import math

OUT = Path(__file__).resolve().parent.parent / "docs" / "charts"
OUT.mkdir(parents=True, exist_ok=True)


def apertura_1_arquitectura() -> str:
    """Chapter 1: AlphaZero Architecture — MCTS search tree + Dual-Head Neural Network geometry."""
    nodes = [
        (450, 260, 14, "#e4572e"),
        (300, 380, 10, "#14b8a6"), (450, 380, 11, "#14b8a6"), (600, 380, 10, "#14b8a6"),
        (230, 500, 7, "#0e7c7b"), (330, 500, 8, "#2dd4bf"),
        (410, 500, 7, "#0e7c7b"), (490, 500, 9, "#e4572e"),
        (570, 500, 7, "#0e7c7b"), (670, 500, 7, "#0e7c7b"),
    ]
    edges = [
        (0, 1), (0, 2), (0, 3),
        (1, 4), (1, 5), (2, 6), (2, 7), (3, 8), (3, 9),
    ]
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 1165" width="215.9mm" height="279.4mm" preserveAspectRatio="xMidYMid slice">',
        '<defs>',
        '  <radialGradient id="g1" cx="50%" cy="38%" r="55%">',
        '    <stop offset="0%" stop-color="#134e4a" stop-opacity="0.75"/>',
        '    <stop offset="65%" stop-color="#0f172a" stop-opacity="0.95"/>',
        '    <stop offset="100%" stop-color="#090d16" stop-opacity="1"/>',
        '  </radialGradient>',
        '</defs>',
        '<rect width="900" height="1165" fill="url(#g1)"/>',
        # Subtle 3x3 & 6x7 background grid motifs centered
        '<g stroke="#1e293b" stroke-width="1.2" opacity="0.6">',
    ]
    for x in range(180, 721, 60):
        svg.append(f'  <line x1="{x}" y1="160" x2="{x}" y2="760"/>')
    for y in range(160, 761, 60):
        svg.append(f'  <line x1="180" y1="{y}" x2="720" y2="{y}"/>')
    svg.append('</g>')

    # Concentric probability rings around root
    for r, op in [(75, 0.25), (145, 0.16), (220, 0.10)]:
        svg.append(f'<circle cx="450" cy="260" r="{r}" fill="none" stroke="#14b8a6" stroke-width="1.4" stroke-dasharray="6,6" opacity="{op}"/>')

    # Tree edges
    for a, b in edges:
        x1, y1, _, _ = nodes[a]
        x2, y2, _, _ = nodes[b]
        col = "#e4572e" if (a == 0 and b == 2) or (a == 2 and b == 7) else "#2dd4bf"
        w = "3" if col == "#e4572e" else "1.8"
        op = "0.9" if col == "#e4572e" else "0.55"
        svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="{col}" stroke-width="{w}" opacity="{op}"/>')

    # Tree nodes
    for x, y, r, col in nodes:
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r + 6}" fill="{col}" opacity="0.18"/>')
        svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}"/>')

    # Lower neural net dual-head lattice
    layers = [
        [(260 + i * 76, 610) for i in range(6)],
        [(290 + i * 64, 685) for i in range(6)],
        [(300, 760), (360, 760), (420, 760), (600, 760)],
    ]
    svg.append('<g stroke="#0e7c7b" stroke-width="1" opacity="0.32">')
    for x1, y1 in layers[0]:
        for x2, y2 in layers[1]:
            svg.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')
    for x1, y1 in layers[1]:
        for x2, y2 in layers[2]:
            svg.append(f'  <line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}"/>')
    svg.append('</g>')
    for li, layer in enumerate(layers):
        for idx, (x, y) in enumerate(layer):
            col = "#e4572e" if (li == 2 and idx == 3) else "#14b8a6"
            r = 8 if li == 2 else 5.5
            svg.append(f'<circle cx="{x}" cy="{y}" r="{r}" fill="{col}" opacity="0.85"/>')

    svg.append('</svg>')
    return "\n".join(svg)


def apertura_2_benchmarks() -> str:
    """Chapter 2: Standard Benchmarks — Logarithmic waves & speedup cascades."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 1165" width="215.9mm" height="279.4mm" preserveAspectRatio="xMidYMid slice">',
        '<defs>',
        '  <radialGradient id="g2" cx="50%" cy="40%" r="58%">',
        '    <stop offset="0%" stop-color="#1e293b" stop-opacity="0.9"/>',
        '    <stop offset="100%" stop-color="#090d16" stop-opacity="1"/>',
        '  </radialGradient>',
        '</defs>',
        '<rect width="900" height="1165" fill="url(#g2)"/>',
    ]
    # Logarithmic reference arcs
    for r in range(100, 380, 45):
        svg.append(f'<circle cx="450" cy="460" r="{r}" fill="none" stroke="#334155" stroke-width="1" opacity="0.45"/>')

    # 6 horizontal comparative bars representing Python pure -> C++ fastmath
    bars = [
        (540, "#e4572e", 0.85),
        (370, "#f59e0b", 0.82),
        (210, "#d97706", 0.80),
        (190, "#0284c7", 0.82),
        (140, "#14b8a6", 0.90),
        (125, "#2dd4bf", 0.95),
    ]
    y = 260
    for w, col, op in bars:
        x = 450 - w / 2
        svg.append(f'<rect x="{x:.1f}" y="{y}" width="{w}" height="28" rx="14" fill="{col}" opacity="{op}"/>')
        svg.append(f'<rect x="{x - 8:.1f}" y="{y - 4}" width="{w + 16}" height="36" rx="18" fill="none" stroke="{col}" stroke-width="1" opacity="0.3"/>')
        y += 62

    # Diagonal speed streaks
    for i in range(9):
        yy = 660 + i * 16
        svg.append(f'<line x1="200" y1="{yy}" x2="700" y2="{yy - 40}" stroke="#0e7c7b" stroke-width="1.2" opacity="{0.12 + i*0.03:.2f}"/>')

    svg.append('</svg>')
    return "\n".join(svg)


def apertura_3_intensivo() -> str:
    """Chapter 3: Intensive Convergence — Connect-4 6x7 disc matrix & winning 4-in-a-row diagonal."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 1165" width="215.9mm" height="279.4mm" preserveAspectRatio="xMidYMid slice">',
        '<defs>',
        '  <radialGradient id="g3" cx="50%" cy="42%" r="55%">',
        '    <stop offset="0%" stop-color="#11323b" stop-opacity="0.9"/>',
        '    <stop offset="100%" stop-color="#090d16" stop-opacity="1"/>',
        '  </radialGradient>',
        '</defs>',
        '<rect width="900" height="1165" fill="url(#g3)"/>',
    ]
    win_cells = {(2, 2), (3, 3), (4, 4), (5, 5)}
    p1_cells = {(5, 1), (5, 3), (4, 2), (4, 3), (3, 4), (2, 2), (3, 3), (4, 4), (5, 5)}
    p2_cells = {(5, 2), (5, 4), (4, 5), (3, 2), (3, 5), (4, 1), (2, 3)}

    ox, oy, step = 225, 230, 75
    svg.append(f'<rect x="{ox - 45}" y="{oy - 45}" width="{6*step + 90}" height="{5*step + 90}" rx="22" fill="#0f172a" stroke="#1e293b" stroke-width="2" opacity="0.85"/>')

    for r in range(6):
        for c in range(7):
            cx = ox + c * step
            cy = oy + r * step
            if (r, c) in win_cells:
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="28" fill="#e4572e" opacity="0.28"/>')
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="21" fill="#e4572e"/>')
            elif (r, c) in p1_cells:
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="20" fill="#e4572e" opacity="0.55"/>')
            elif (r, c) in p2_cells:
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="20" fill="#14b8a6" opacity="0.65"/>')
            else:
                svg.append(f'<circle cx="{cx}" cy="{cy}" r="18" fill="#1e293b" opacity="0.6"/>')

    # Highlight winning line
    x1, y1 = ox + 2 * step, oy + 2 * step
    x2, y2 = ox + 5 * step, oy + 5 * step
    svg.append(f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" stroke="#fde68a" stroke-width="4" stroke-linecap="round" opacity="0.85"/>')
    svg.append('</svg>')
    return "\n".join(svg)


def apertura_4_analisis() -> str:
    """Chapter 4: Microarchitecture & SSE2 SIMD — 4-wide vector lanes converging in parallel."""
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 900 1165" width="215.9mm" height="279.4mm" preserveAspectRatio="xMidYMid slice">',
        '<defs>',
        '  <radialGradient id="g4" cx="50%" cy="40%" r="55%">',
        '    <stop offset="0%" stop-color="#172554" stop-opacity="0.75"/>',
        '    <stop offset="65%" stop-color="#0f172a" stop-opacity="0.95"/>',
        '    <stop offset="100%" stop-color="#090d16" stop-opacity="1"/>',
        '  </radialGradient>',
        '</defs>',
        '<rect width="900" height="1165" fill="url(#g4)"/>',
    ]
    # 2 x 4-wide SSE2 registers (xmm0 & xmm1) unrolled 8-wide
    lane_colors = ["#14b8a6", "#2dd4bf", "#0ea5e9", "#38bdf8"]
    for block, bx in enumerate([210, 490]):
        svg.append(f'<rect x="{bx - 12}" y="250" width="212" height="390" rx="16" fill="#0f172a" stroke="#334155" stroke-width="1.5" opacity="0.7"/>')
        for row in range(4):
            ry = 275 + row * 88
            for lane in range(4):
                lx = bx + lane * 48
                col = "#e4572e" if row == 3 else lane_colors[lane]
                op = 0.85 if row in (0, 3) else 0.5
                svg.append(f'<rect x="{lx}" y="{ry}" width="38" height="54" rx="6" fill="{col}" opacity="{op}"/>')
                if row < 3:
                    svg.append(f'<line x1="{lx + 19}" y1="{ry + 56}" x2="{lx + 19}" y2="{ry + 86}" stroke="{lane_colors[lane]}" stroke-width="1.5" opacity="0.45"/>')

    # Horizontal reduction lines converging to scalar sum
    for bx in (304, 584):
        svg.append(f'<path d="M {bx} 640 C {bx} 700, 450 690, 450 740" fill="none" stroke="#e4572e" stroke-width="2.5" opacity="0.8"/>')
    svg.append('<circle cx="450" cy="755" r="24" fill="#e4572e" opacity="0.22"/>')
    svg.append('<circle cx="450" cy="755" r="14" fill="#e4572e"/>')
    svg.append('</svg>')
    return "\n".join(svg)


def main():
    (OUT / "apertura-1.svg").write_text(apertura_1_arquitectura(), encoding="utf-8")
    (OUT / "apertura-2.svg").write_text(apertura_2_benchmarks(), encoding="utf-8")
    (OUT / "apertura-3.svg").write_text(apertura_3_intensivo(), encoding="utf-8")
    (OUT / "apertura-4.svg").write_text(apertura_4_analisis(), encoding="utf-8")
    print("Generated 4 chapter-opener SVGs in", OUT)


if __name__ == "__main__":
    main()
