#!/usr/bin/env python3
"""
Collect per-iteration training curves across ALL 6 AlphaZero implementations:
  - python-pure, python-numpy, rust, cpp, cpp-fastmath, asm
Games:
  - Tic-Tac-Toe (8 iterations x 8 games x 25 sims, 5 epochs)
  - Connect-4   (6 iterations x 4 games x 20 sims, 4 epochs)

Outputs structured per-iteration medians to benchmarks/curves.json.
"""

import json
import os
import statistics
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINGW_BIN = r"C:\msys64\mingw64\bin"

ENV = os.environ.copy()
if os.path.isdir(MINGW_BIN):
    ENV["PATH"] = MINGW_BIN + os.pathsep + ENV.get("PATH", "")


def run_with_trace(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, env=ENV, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Failed ({proc.returncode}): {' '.join(cmd)}\n{proc.stderr}\n{proc.stdout}")
    traces = []
    summary = None
    for line in proc.stdout.strip().splitlines():
        if line.startswith("TRACE "):
            traces.append(json.loads(line[6:]))
        elif line.startswith("{"):
            summary = json.loads(line)
    return traces, summary


def collect_engine(label, base_cmd, args, warmup, runs):
    cmd = base_cmd + args + ["--trace", "--json"]
    print(f"  -> {label:14s} (warmup={warmup}, runs={runs}) ... ", end="", flush=True)
    for _ in range(warmup):
        run_with_trace(cmd)
    all_traces = []
    for _ in range(runs):
        tr, _ = run_with_trace(cmd)
        all_traces.append(tr)

    n_iters = len(all_traces[0])
    agg = []
    for i in range(n_iters):
        step = {"iter": i + 1}
        for k in ("sp_ms", "tr_ms", "iter_ms", "sims_per_sec"):
            step[k] = round(statistics.median([run[i][k] for run in all_traces]), 3 if k != "sims_per_sec" else 1)
        for k in ("sims", "buffer", "policy_loss", "value_loss"):
            step[k] = all_traces[0][i][k]
        agg.append(step)

    p0, pN = agg[0]["policy_loss"], agg[-1]["policy_loss"]
    v0, vN = agg[0]["value_loss"], agg[-1]["value_loss"]
    tN = agg[-1]["iter_ms"]
    spsN = agg[-1]["sims_per_sec"]
    print(f"p_loss: {p0:.3f}->{pN:.3f} | v_loss: {v0:.3f}->{vN:.3f} | last_iter={tN:7.2f}ms | sps={spsN:9.1f}")
    return {"label": label, "iters": agg}


def main():
    py_exe = sys.executable
    cpp_std = str(ROOT / "cpp" / "build" / "alphazero_cpp.exe")
    cpp_fast = str(ROOT / "cpp" / "build" / "alphazero_cpp_fastmath.exe")
    rust_exe = str(ROOT / "rust" / "target" / "release" / "alphazero_rust.exe")
    asm_exe = str(ROOT / "asm" / "build" / "alphazero_asm.exe")

    compiled_only = "--compiled-only" in sys.argv
    out_path = ROOT / "benchmarks" / "curves.json"

    engines = [
        ("python-pure",  [py_exe, str(ROOT / "python" / "alphazero.py"), "--backend", "pure"],  0, 1),
        ("python-numpy", [py_exe, str(ROOT / "python" / "alphazero.py"), "--backend", "numpy"], 1, 3),
        ("rust",         [rust_exe], 2, 9),
        ("cpp",          [cpp_std],  2, 9),
        ("cpp-fastmath", [cpp_fast], 2, 9),
        ("asm",          [asm_exe],  2, 9),
    ]

    ttt_args = ["--game", "ttt", "--iters", "8", "--games", "8", "--sims", "25",
                "--epochs", "5", "--batch", "32", "--eval-games", "0", "--seed", "42"]
    c4_args  = ["--game", "c4",  "--iters", "6", "--games", "4", "--sims", "20",
                "--epochs", "4", "--batch", "32", "--eval-games", "0", "--seed", "42"]

    if compiled_only and out_path.exists():
        with open(out_path, "r", encoding="utf-8") as f:
            prev = json.load(f)
        prev_ttt = {s["label"]: s for s in prev["ttt"]}
        prev_c4 = {s["label"]: s for s in prev["c4"]}
    else:
        prev_ttt, prev_c4 = {}, {}

    data = {
        "config": {
            "ttt": {"iters": 8, "games": 8, "sims": 25, "epochs": 5, "batch": 32, "seed": 42},
            "c4":  {"iters": 6, "games": 4, "sims": 20, "epochs": 4, "batch": 32, "seed": 42},
        },
        "ttt": [],
        "c4": [],
    }

    print("=== CURVES: TIC-TAC-TOE (8 iters x 8 games x 25 sims, 5 epochs) ===")
    for label, cmd, wu, nr in engines:
        if compiled_only and label.startswith("python") and label in prev_ttt:
            data["ttt"].append(prev_ttt[label])
            print(f"  -> {label:14s} (kept from previous curves.json)")
        else:
            data["ttt"].append(collect_engine(label, cmd, ttt_args, wu, nr))

    print("\n=== CURVES: CONNECT-4 (6 iters x 4 games x 20 sims, 4 epochs) ===")
    for label, cmd, wu, nr in engines:
        if compiled_only and label.startswith("python") and label in prev_c4:
            data["c4"].append(prev_c4[label])
            print(f"  -> {label:14s} (kept from previous curves.json)")
        else:
            data["c4"].append(collect_engine(label, cmd, c4_args, wu, nr))

    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)
    print(f"\nSaved per-iteration curves to {out_path}")


if __name__ == "__main__":
    main()
