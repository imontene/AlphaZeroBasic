#!/usr/bin/env python3
"""
Unified Benchmark Harness for AlphaZeroBasic.
Runs standardized & intensive benchmarks across:
  - Python (Pure Python)
  - Python (NumPy NN)
  - Rust (--release, target-cpu=native)
  - C++20 (-O3 -march=native, IEEE-754)
  - C++20 (-O3 -march=native -ffast-math)
  - x86-64 Assembly (pure GAS Intel syntax + SSE2 SIMD)

Saves all raw & aggregated metrics to benchmarks/results.json.
"""

import json
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MINGW_BIN = r"C:\msys64\mingw64\bin"

ENV = os.environ.copy()
if os.path.isdir(MINGW_BIN):
    ENV["PATH"] = MINGW_BIN + os.pathsep + ENV.get("PATH", "")


def run_once(cmd):
    proc = subprocess.run(cmd, capture_output=True, text=True, env=ENV, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Command failed ({proc.returncode}): {' '.join(cmd)}\nSTDERR: {proc.stderr}\nSTDOUT: {proc.stdout}")
    line = proc.stdout.strip().splitlines()[-1]
    return json.loads(line)


def benchmark_engine(label, base_cmd, game_args, warmup_runs, timed_runs):
    cmd = base_cmd + game_args + ["--json"]
    print(f"  -> {label:16s} (warmup={warmup_runs}, runs={timed_runs}) ... ", end="", flush=True)
    for _ in range(warmup_runs):
        run_once(cmd)
    runs = []
    for _ in range(timed_runs):
        runs.append(run_once(cmd))

    def med(key):
        return round(statistics.median([r[key] for r in runs]), 3)

    totals = [r["total_ms"] for r in runs]
    sp_vals = [r["selfplay_ms"] for r in runs]
    tr_vals = [r["train_ms"] for r in runs]
    ev_vals = [r["eval_ms"] for r in runs]
    sps_vals = [r["sims_per_sec"] for r in runs]

    sample = runs[0]
    agg = {
        "label": label,
        "game": sample["game"],
        "timed_runs": timed_runs,
        "total_ms_median": round(statistics.median(totals), 3),
        "total_ms_min": round(min(totals), 3),
        "total_ms_max": round(max(totals), 3),
        "total_ms_stdev": round(statistics.stdev(totals), 3) if len(totals) > 1 else 0.0,
        "selfplay_ms_median": round(statistics.median(sp_vals), 3),
        "train_ms_median": round(statistics.median(tr_vals), 3),
        "eval_ms_median": round(statistics.median(ev_vals), 3),
        "sims_per_sec_median": round(statistics.median(sps_vals), 1),
        "total_sims": sample["total_sims"],
        "eval_sims_total": sample["eval_sims_total"],
        "total_samples": sample["total_samples"],
        "final_policy_loss": sample["final_policy_loss"],
        "final_value_loss": sample["final_value_loss"],
        "eval_wins": sample["eval_wins"],
        "eval_draws": sample["eval_draws"],
        "eval_losses": sample["eval_losses"],
        "eval_score_pct": sample["eval_score_pct"],
        "raw_totals_ms": totals,
    }
    print(
        f"median={agg['total_ms_median']:9.2f}ms "
        f"(sp={agg['selfplay_ms_median']:8.2f}, tr={agg['train_ms_median']:7.2f}, ev={agg['eval_ms_median']:6.2f}) | "
        f"sims/s={agg['sims_per_sec_median']:9.1f} | "
        f"loss=({agg['final_policy_loss']:.4f}, {agg['final_value_loss']:.4f}) | "
        f"W/D/L={agg['eval_wins']}/{agg['eval_draws']}/{agg['eval_losses']} ({agg['eval_score_pct']:.1f}%)"
    )
    return agg


def get_tool_version(cmd):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, env=ENV)
        return r.stdout.strip().splitlines()[0] if r.stdout else "unknown"
    except Exception:
        return "unknown"


def main():
    py_exe = sys.executable
    cpp_std = str(ROOT / "cpp" / "build" / "alphazero_cpp.exe")
    cpp_fast = str(ROOT / "cpp" / "build" / "alphazero_cpp_fastmath.exe")
    rust_exe = str(ROOT / "rust" / "target" / "release" / "alphazero_rust.exe")
    asm_exe = str(ROOT / "asm" / "build" / "alphazero_asm.exe")

    engines_all = [
        ("python-pure",   [py_exe, str(ROOT / "python" / "alphazero.py"), "--backend", "pure"],  0, 1),
        ("python-numpy",  [py_exe, str(ROOT / "python" / "alphazero.py"), "--backend", "numpy"], 1, 3),
        ("rust",          [rust_exe], 1, 5),
        ("cpp",           [cpp_std],  1, 5),
        ("cpp-fastmath",  [cpp_fast], 1, 5),
        ("asm",           [asm_exe],  1, 5),
    ]

    engines_compiled = [
        ("rust",         [rust_exe], 1, 3),
        ("cpp",          [cpp_std],  1, 3),
        ("cpp-fastmath", [cpp_fast], 1, 3),
        ("asm",          [asm_exe],  1, 3),
    ]

    std_ttt_args = ["--game", "ttt", "--iters", "4", "--games", "10", "--sims", "40",
                    "--epochs", "5", "--batch", "32", "--eval-games", "20", "--eval-sims", "25", "--seed", "42"]
    std_c4_args  = ["--game", "c4",  "--iters", "3", "--games", "6",  "--sims", "30",
                    "--epochs", "4", "--batch", "32", "--eval-games", "12", "--eval-sims", "20", "--seed", "42"]

    int_ttt_args = ["--game", "ttt", "--iters", "10", "--games", "30", "--sims", "80",
                    "--epochs", "8", "--batch", "32", "--eval-games", "40", "--eval-sims", "50", "--seed", "42"]
    int_c4_args  = ["--game", "c4",  "--iters", "8",  "--games", "15", "--sims", "60",
                    "--epochs", "6", "--batch", "32", "--eval-games", "20", "--eval-sims", "40", "--seed", "42"]

    results = {
        "metadata": {
            "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python_version": platform.python_version(),
            "gcc_version": get_tool_version(["g++", "--version"]),
            "rustc_version": get_tool_version(["rustc", "--version"]),
            "gas_version": get_tool_version(["as", "--version"]),
        },
        "standard": {"ttt": [], "c4": []},
        "intensive": {"ttt": [], "c4": []},
    }

    print("=== SUITE A1: STANDARD TIC-TAC-TOE (ALL 6 RUNNERS) ===")
    for label, cmd, wu, tr in engines_all:
        results["standard"]["ttt"].append(benchmark_engine(label, cmd, std_ttt_args, wu, tr))

    print("\n=== SUITE A2: STANDARD CONNECT-4 (ALL 6 RUNNERS) ===")
    for label, cmd, wu, tr in engines_all:
        results["standard"]["c4"].append(benchmark_engine(label, cmd, std_c4_args, wu, tr))

    print("\n=== SUITE B1: INTENSIVE TIC-TAC-TOE (COMPILED: RUST, C++, C++ FASTMATH, ASM) ===")
    for label, cmd, wu, tr in engines_compiled:
        results["intensive"]["ttt"].append(benchmark_engine(label, cmd, int_ttt_args, wu, tr))

    print("\n=== SUITE B2: INTENSIVE CONNECT-4 (COMPILED: RUST, C++, C++ FASTMATH, ASM) ===")
    for label, cmd, wu, tr in engines_compiled:
        results["intensive"]["c4"].append(benchmark_engine(label, cmd, int_c4_args, wu, tr))

    out_path = ROOT / "benchmarks" / "results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved benchmark results to {out_path}")


if __name__ == "__main__":
    main()
