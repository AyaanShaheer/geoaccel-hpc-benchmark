#!/usr/bin/env python3
"""Generate throughput vs. peak VRAM comparison charts from LLM benchmark CSVs."""

import argparse
import csv
from pathlib import Path
import matplotlib.pyplot as plt


RESULTS_DIR = Path(__file__).resolve().parent / "results"


def load_rows(csv_path: Path) -> list[dict]:
    with csv_path.open() as f:
        return list(csv.DictReader(f))


def plot_llm_benchmark(rows: list[dict], tag: str) -> Path:
    model_name = rows[0]["model"]
    gpu_devices = [r["device"] for r in rows if r["device"] != "CPU"]
    hw_label = gpu_devices[0] if gpu_devices else "CPU"

    labels = [f"{r['mode']}\n(bs={r['batch_size']})" for r in rows]
    tps = [float(r["tokens_per_sec"]) for r in rows]
    vram = [float(r["peak_vram_mb"]) for r in rows]

    colors = []
    for r in rows:
        if r["mode"].startswith("cpu"):
            colors.append("#718096")
        elif "fp16" in r["mode"]:
            colors.append("#2b6cb0")
        else:
            colors.append("#38a169")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.8), dpi=160)

    # Panel 1: Generation throughput
    bars1 = ax1.bar(labels, tps, color=colors)
    ax1.set_ylabel("Throughput (tokens/sec — higher is better)", fontsize=10)
    ax1.set_title("LLM Generation Throughput", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.tick_params(axis="x", labelsize=8.5)
    for bar, val in zip(bars1, tps):
        ax1.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(tps) * 0.02,
            f"{val:.1f}",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    # Panel 2: Peak GPU VRAM footprint
    gpu_rows = [r for r in rows if r["device"] != "CPU"]
    gpu_labels = [f"{r['mode']}\n(bs={r['batch_size']})" for r in gpu_rows]
    gpu_vram = [float(r["peak_vram_mb"]) for r in gpu_rows]
    gpu_colors = ["#2b6cb0" if "fp16" in r["mode"] else "#38a169" for r in gpu_rows]

    bars2 = ax2.bar(gpu_labels, gpu_vram, color=gpu_colors)
    ax2.set_ylabel("Peak GPU VRAM (MB — lower is better)", fontsize=10)
    ax2.set_title("Peak VRAM Footprint (FP16 vs. 4-bit NF4)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.tick_params(axis="x", labelsize=8.5)
    for bar, val in zip(bars2, gpu_vram):
        ax2.text(
            bar.get_x() + bar.get_width() / 2,
            val + max(gpu_vram) * 0.02,
            f"{val:.0f} MB",
            ha="center",
            fontsize=8.5,
            fontweight="bold",
        )

    fig.suptitle(f"LLM Inference Trade-offs: {model_name} ({hw_label})", fontsize=12, fontweight="bold")
    plt.tight_layout()

    out_path = RESULTS_DIR / f"llm_comparison_{tag}.png"
    plt.savefig(out_path)
    plt.close()
    return out_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Plot LLM inference benchmark results")
    parser.add_argument("--tag", type=str, default="local_rtx3050")
    args = parser.parse_args()

    csv_path = RESULTS_DIR / f"llm_bench_{args.tag}.csv"
    rows = load_rows(csv_path)
    out = plot_llm_benchmark(rows, args.tag)
    print(f"Generated LLM chart: {out}")


if __name__ == "__main__":
    main()
