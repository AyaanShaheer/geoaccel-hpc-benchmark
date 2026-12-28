#!/usr/bin/env python3
"""
Automated multi-backend benchmark and numerical accuracy verification suite.
Produces reproducible CSV outputs for local (RTX 3050) and cloud (AWS) runs.
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
import numpy as np

from src.cpu_baseline import run_simulation


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "benchmarks" / "results"


def run_json_cmd(cmd: list[str]) -> dict:
    env = os.environ.copy()
    env["PYTHONPATH"] = str(ROOT)
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, env=env)
    lines = [line.strip() for line in proc.stdout.splitlines() if line.strip()]
    return json.loads(lines[-1])


def get_backend_commands(py: str, size: int, steps: int, include_gpu: bool, save_out: str | None = None) -> list[tuple[str, list[str]]]:
    extra = ["--save-out", save_out] if save_out else []
    cmds = [
        ("python_numpy", [py, "src/cpu_baseline.py", "--size", str(size), "--steps", str(steps), "--mode", "numpy", *extra]),
        ("cpp_openmp_1t", ["./build/cpu_openmp", "--size", str(size), "--steps", str(steps), "--threads", "1", *extra]),
        ("cpp_openmp_max", ["./build/cpu_openmp", "--size", str(size), "--steps", str(steps), *extra]),
    ]
    if include_gpu:
        cmds.extend([
            ("python_cupy", [py, "src/gpu_python.py", "--size", str(size), "--steps", str(steps), "--mode", "cupy", *extra]),
            ("python_numba", [py, "src/gpu_python.py", "--size", str(size), "--steps", str(steps), "--mode", "numba", *extra]),
            ("cuda_naive", ["./build/gpu_cuda", "--size", str(size), "--steps", str(steps), "--mode", "naive", *extra]),
            ("cuda_shared", ["./build/gpu_cuda", "--size", str(size), "--steps", str(steps), "--mode", "shared", *extra]),
        ])
    return cmds


def verify_accuracy(py: str, include_gpu: bool, n: int = 512, steps: int = 100) -> list[dict]:
    """Compare every backend against the Python/NumPy reference grid."""
    ref_grid, _ = run_simulation(n=n, steps=steps, mode="numpy")
    rows = []

    with tempfile.TemporaryDirectory() as tmpdir:
        for label, cmd in get_backend_commands(py, n, steps, include_gpu):
            if label == "python_numpy":
                continue
            out_path = Path(tmpdir) / f"{label}.bin"
            run_json_cmd(cmd + ["--save-out", str(out_path)])
            arr = np.fromfile(out_path, dtype=np.float32).reshape((n, n))
            diff = arr.astype(np.float64) - ref_grid.astype(np.float64)
            max_err = float(np.max(np.abs(diff)))
            rmse = float(np.sqrt(np.mean(diff ** 2)))
            rows.append({
                "backend": label,
                "grid_size": n,
                "steps": steps,
                "max_abs_error": f"{max_err:.3e}",
                "rmse": f"{rmse:.3e}",
                "status": "PASS" if (max_err < 1e-4 and rmse < 1e-5) else "FAIL",
            })
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full GeoAccel benchmark suite")
    parser.add_argument("--tag", type=str, default="local_rtx3050", help="Hardware tag for output files")
    parser.add_argument("--sizes", type=int, nargs="+", default=[512, 1024, 2048, 4096])
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--cpu-only", action="store_true", help="Skip GPU backends")
    args = parser.parse_args()

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    py = sys.executable
    include_gpu = not args.cpu_only

    print(f"=== Running Accuracy Verification (512x512, 100 steps) ===")
    acc_rows = verify_accuracy(py, include_gpu)
    acc_csv = RESULTS_DIR / f"accuracy_{args.tag}.csv"
    with acc_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["backend", "grid_size", "steps", "max_abs_error", "rmse", "status"])
        writer.writeheader()
        writer.writerows(acc_rows)
    for r in acc_rows:
        print(f"  {r['backend']:<16} max_err={r['max_abs_error']}  rmse={r['rmse']}  [{r['status']}]")

    print(f"\n=== Running Scaling Benchmarks (tag={args.tag}, steps={args.steps}) ===")
    fieldnames = [
        "tag", "backend", "gpu", "grid_size", "steps", "threads",
        "elapsed_sec", "total_elapsed_sec", "transfer_sec", "mlups", "total_mlups"
    ]
    bench_rows = []

    for size in args.sizes:
        print(f"\n--- Grid {size}x{size} ---")
        for label, cmd in get_backend_commands(py, size, args.steps, include_gpu):
            # Skip slow NumPy on huge cloud grids (>= 8192)
            if label == "python_numpy" and size >= 8192:
                continue
            data = run_json_cmd(cmd)
            row = {
                "tag": args.tag,
                "backend": data.get("backend", label),
                "gpu": data.get("gpu", "CPU"),
                "grid_size": data["grid_size"],
                "steps": data["steps"],
                "threads": data.get("threads", ""),
                "elapsed_sec": data["elapsed_sec"],
                "total_elapsed_sec": data.get("total_elapsed_sec", data["elapsed_sec"]),
                "transfer_sec": data.get("transfer_sec", 0.0),
                "mlups": data["mlups"],
                "total_mlups": data.get("total_mlups", data["mlups"]),
            }
            bench_rows.append(row)
            print(f"  {row['backend']:<16} kernel={row['elapsed_sec']:>8.4f}s  total={row['total_elapsed_sec']:>8.4f}s  MLUPS={row['mlups']:>9.2f}")

    bench_csv = RESULTS_DIR / f"benchmark_{args.tag}.csv"
    with bench_csv.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(bench_rows)

    print(f"\nSaved:\n  - {acc_csv}\n  - {bench_csv}")


if __name__ == "__main__":
    main()
