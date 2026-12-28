#!/usr/bin/env python3
"""Generate publication-quality scaling and PCIe overhead charts from benchmark CSVs."""

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import matplotlib.pyplot as plt


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def plot_scaling(rows: list[dict], tag: str) -> Path:
    by_backend: dict[str, list[tuple[int, float]]] = defaultdict(list)
    gpu_name = "GPU"
    for r in rows:
        by_backend[r["backend"]].append((int(r["grid_size"]), float(r["mlups"])))
        if r["gpu"] != "CPU":
            gpu_name = r["gpu"]

    plt.figure(figsize=(9, 5.5), dpi=160)
    markers = ["o", "s", "^", "D", "v", "P", "X"]
    for idx, (backend, pts) in enumerate(by_backend.items()):
        pts.sort(key=lambda x: x[0])
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        plt.plot(xs, ys, marker=markers[idx % len(markers)], linewidth=2.2, label=backend)

    plt.xscale("log", base=2)
    plt.yscale("log")
    sizes = sorted({int(r["grid_size"]) for r in rows})
    plt.xticks(sizes, [f"{s}x{s}" for s in sizes])
    plt.xlabel("2D Terrain Grid Size (N x N)", fontsize=11)
    plt.ylabel("Throughput (MLUPS, log scale — higher is better)", fontsize=11)
    plt.title(f"2D Spatial Diffusion Scaling: CPU vs. GPU ({gpu_name})", fontsize=12, fontweight="bold")
    plt.grid(True, which="both", linestyle="--", alpha=0.4)
    plt.legend(loc="best", frameon=True)
    plt.tight_layout()

    out_path = RESULTS_DIR / f"throughput_scaling_{tag}.png"
    plt.savefig(out_path)
    plt.close()
    return out_path


def plot_gpu_breakdown(rows: list[dict], tag: str) -> Path:
    gpu_rows = [r for r in rows if r["gpu"] != "CPU"]
    max_size = max(int(r["grid_size"]) for r in gpu_rows)
    selected = [r for r in gpu_rows if int(r["grid_size"]) == max_size]
    gpu_name = selected[0]["gpu"]

    backends = [r["backend"] for r in selected]
    kernel_ms = [float(r["elapsed_sec"]) * 1000.0 for r in selected]
    transfer_ms = [float(r["transfer_sec"]) * 1000.0 for r in selected]

    plt.figure(figsize=(8.5, 5), dpi=160)
    x = range(len(backends))
    plt.bar(x, kernel_ms, label="GPU Kernel Execution (ms)", color="#2b6cb0")
    plt.bar(x, transfer_ms, bottom=kernel_ms, label="PCIe H2D + D2H Transfer (ms)", color="#ed8936")

    for i, (k, t) in enumerate(zip(kernel_ms, transfer_ms)):
        plt.text(i, k + t + (max(kernel_ms) * 0.02), f"{k + t:.1f} ms", ha="center", fontsize=9, fontweight="bold")

    plt.xticks(list(x), backends, rotation=15)
    plt.ylabel("End-to-End Time (ms — lower is better)", fontsize=11)
    plt.title(f"GPU Compute vs. PCIe Transfer Overhead ({max_size}x{max_size}, 200 steps | {gpu_name})", fontsize=11, fontweight="bold")
    plt.grid(axis="y", linestyle="--", alpha=0.4)
    plt.legend()
    plt.tight_layout()

    out_path = RESULTS_DIR / f"gpu_breakdown_{tag}.png"
    plt.savefig(out_path)
    plt.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", type=str, default="local_rtx3050")
    args = parser.parse_args()

    csv_path = RESULTS_DIR / f"benchmark_{args.tag}.csv"
    rows = load_rows(csv_path)
    p1 = plot_scaling(rows, args.tag)
    p2 = plot_gpu_breakdown(rows, args.tag)
    print(f"Generated charts:\n  - {p1}\n  - {p2}")


if __name__ == "__main__":
    main()
