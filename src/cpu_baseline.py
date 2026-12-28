#!/usr/bin/env python3
"""
2D Spatial Diffusion Baseline (Naive Python & Vectorized NumPy).
Reference implementation for validating C++/OpenMP and CUDA GPU ports.
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np


ALPHA = np.float32(0.2)


def init_grid(n: int) -> np.ndarray:
    """Create deterministic NxN float32 grid with a centered hot zone."""
    grid = np.zeros((n, n), dtype=np.float32)
    start, end = n // 4, (3 * n) // 4
    grid[start:end, start:end] = np.float32(100.0)
    return grid


def step_naive(u: np.ndarray, u_next: np.ndarray, alpha: np.float32 = ALPHA) -> None:
    """Pure Python nested-loop stencil update (intentionally slow reference)."""
    n = u.shape[0]
    a = float(alpha)
    for i in range(1, n - 1):
        for j in range(1, n - 1):
            u_next[i, j] = u[i, j] + a * (
                u[i + 1, j] + u[i - 1, j] + u[i, j + 1] + u[i, j - 1] - 4.0 * u[i, j]
            )


def step_numpy(u: np.ndarray, u_next: np.ndarray, alpha: np.float32 = ALPHA) -> None:
    """Vectorized NumPy stencil update using preallocated double-buffering."""
    u_next[1:-1, 1:-1] = u[1:-1, 1:-1] + alpha * (
        u[2:, 1:-1] + u[:-2, 1:-1] + u[1:-1, 2:] + u[1:-1, :-2] - np.float32(4.0) * u[1:-1, 1:-1]
    )


def run_simulation(n: int, steps: int, mode: str) -> tuple[np.ndarray, float]:
    """Run diffusion simulation and return (final_grid, elapsed_seconds)."""
    u = init_grid(n)
    u_next = np.zeros_like(u)
    stepper = step_numpy if mode == "numpy" else step_naive

    t0 = time.perf_counter()
    for _ in range(steps):
        stepper(u, u_next, ALPHA)
        u, u_next = u_next, u  # Zero-copy pointer swap (double buffering)
    elapsed = time.perf_counter() - t0
    return u, elapsed


def compute_metrics(n: int, steps: int, elapsed: float, mode: str) -> dict:
    interior_cells = (n - 2) * (n - 2)
    mlups = (interior_cells * steps) / (elapsed * 1e6)
    return {
        "backend": f"python_{mode}",
        "grid_size": n,
        "steps": steps,
        "elapsed_sec": round(elapsed, 6),
        "mlups": round(mlups, 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Diffusion CPU Baseline")
    parser.add_argument("--size", type=int, default=512, help="Grid dimension N (NxN)")
    parser.add_argument("--steps", type=int, default=100, help="Number of time steps")
    parser.add_argument("--mode", choices=["numpy", "naive"], default="numpy")
    parser.add_argument("--save-out", type=Path, default=None, help="Save raw float32 binary output")
    args = parser.parse_args()

    result, elapsed = run_simulation(args.size, args.steps, args.mode)
    metrics = compute_metrics(args.size, args.steps, elapsed, args.mode)

    if args.save_out:
        args.save_out.parent.mkdir(parents=True, exist_ok=True)
        result.tofile(args.save_out)

    print(json.dumps(metrics))


if __name__ == "__main__":
    main()

