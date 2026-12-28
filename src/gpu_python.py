#!/usr/bin/env python3
"""
2D Spatial Diffusion using Python GPU Libraries (CuPy & Numba CUDA).
Compares high-level array syntax (CuPy) vs. fused Python CUDA kernels (Numba).
"""

import argparse
import json
import time
from pathlib import Path
import numpy as np

from src.cpu_baseline import ALPHA, init_grid


def run_cupy(n: int, steps: int) -> tuple[np.ndarray, dict]:
    import os
    prev_cuda_path = os.environ.get("CUDA_PATH")
    if not prev_cuda_path and Path("/usr/include/cuda_runtime.h").exists():
        os.environ["CUDA_PATH"] = "/usr"
    try:
        return _run_cupy_impl(n, steps)
    finally:
        if prev_cuda_path is None:
            os.environ.pop("CUDA_PATH", None)
        else:
            os.environ["CUDA_PATH"] = prev_cuda_path


def _run_cupy_impl(n: int, steps: int) -> tuple[np.ndarray, dict]:
    import cupy as cp

    # Warm up CuPy elementwise kernel compilation on a tiny grid
    warm = cp.zeros((16, 16), dtype=cp.float32)
    warm_next = cp.zeros_like(warm)
    warm_next[1:-1, 1:-1] = warm[1:-1, 1:-1] + cp.float32(ALPHA) * (
        warm[2:, 1:-1] + warm[:-2, 1:-1] + warm[1:-1, 2:] + warm[1:-1, :-2] - cp.float32(4.0) * warm[1:-1, 1:-1]
    )
    cp.cuda.Stream.null.synchronize()

    h_u = init_grid(n)
    ev_start = cp.cuda.Event()
    ev_stop = cp.cuda.Event()

    wall_t0 = time.perf_counter()
    d_u = cp.asarray(h_u)
    d_u_next = cp.zeros_like(d_u)

    a = cp.float32(ALPHA)
    four = cp.float32(4.0)

    ev_start.record()
    for _ in range(steps):
        d_u_next[1:-1, 1:-1] = d_u[1:-1, 1:-1] + a * (
            d_u[2:, 1:-1] + d_u[:-2, 1:-1] + d_u[1:-1, 2:] + d_u[1:-1, :-2] - four * d_u[1:-1, 1:-1]
        )
        d_u, d_u_next = d_u_next, d_u
    ev_stop.record()
    ev_stop.synchronize()

    result = cp.asnumpy(d_u)
    wall_t1 = time.perf_counter()

    kernel_sec = float(cp.cuda.get_elapsed_time(ev_start, ev_stop)) / 1000.0
    total_sec = wall_t1 - wall_t0
    transfer_sec = max(0.0, total_sec - kernel_sec)
    gpu_name = cp.cuda.runtime.getDeviceProperties(0)["name"].decode("utf-8")

    return result, _format_metrics("python_cupy", gpu_name, n, steps, kernel_sec, total_sec, transfer_sec)


def run_numba(n: int, steps: int) -> tuple[np.ndarray, dict]:
    from numba import cuda

    @cuda.jit
    def diffusion_numba_kernel(u, u_next, alpha):
        # Map x -> col, y -> row for coalesced global memory access across warps
        col, row = cuda.grid(2)
        row += 1
        col += 1
        size = u.shape[0]
        if row < size - 1 and col < size - 1:
            c = u[row, col]
            u_next[row, col] = c + alpha * (
                u[row + 1, col] + u[row - 1, col] + u[row, col + 1] + u[row, col - 1] - np.float32(4.0) * c
            )

    threads_per_block = (32, 16)

    # Warm up Numba PTX/CUDA JIT compilation
    w_u = cuda.to_device(np.zeros((16, 16), dtype=np.float32))
    w_next = cuda.device_array_like(w_u)
    diffusion_numba_kernel[(1, 1), threads_per_block](w_u, w_next, np.float32(ALPHA))
    cuda.synchronize()

    h_u = init_grid(n)
    blocks_x = (n - 2 + threads_per_block[0] - 1) // threads_per_block[0]
    blocks_y = (n - 2 + threads_per_block[1] - 1) // threads_per_block[1]
    blocks_per_grid = (blocks_x, blocks_y)

    ev_start = cuda.event()
    ev_stop = cuda.event()

    wall_t0 = time.perf_counter()
    d_u = cuda.to_device(h_u)
    d_u_next = cuda.to_device(np.zeros_like(h_u))

    ev_start.record()
    for _ in range(steps):
        diffusion_numba_kernel[blocks_per_grid, threads_per_block](d_u, d_u_next, np.float32(ALPHA))
        d_u, d_u_next = d_u_next, d_u
    ev_stop.record()
    ev_stop.synchronize()

    result = d_u.copy_to_host()
    wall_t1 = time.perf_counter()

    kernel_sec = float(cuda.event_elapsed_time(ev_start, ev_stop)) / 1000.0
    total_sec = wall_t1 - wall_t0
    transfer_sec = max(0.0, total_sec - kernel_sec)
    gpu_name = cuda.get_current_device().name.decode("utf-8")

    return result, _format_metrics("python_numba", gpu_name, n, steps, kernel_sec, total_sec, transfer_sec)


def _format_metrics(
    backend: str, gpu: str, n: int, steps: int, kernel_sec: float, total_sec: float, transfer_sec: float
) -> dict:
    interior = (n - 2) * (n - 2)
    return {
        "backend": backend,
        "gpu": gpu,
        "grid_size": n,
        "steps": steps,
        "elapsed_sec": round(kernel_sec, 6),
        "total_elapsed_sec": round(total_sec, 6),
        "transfer_sec": round(transfer_sec, 6),
        "mlups": round((interior * steps) / (kernel_sec * 1e6), 2),
        "total_mlups": round((interior * steps) / (total_sec * 1e6), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="2D Diffusion Python GPU Libraries")
    parser.add_argument("--size", type=int, default=1024)
    parser.add_argument("--steps", type=int, default=200)
    parser.add_argument("--mode", choices=["cupy", "numba"], default="cupy")
    parser.add_argument("--save-out", type=Path, default=None)
    args = parser.parse_args()

    result, metrics = run_cupy(args.size, args.steps) if args.mode == "cupy" else run_numba(args.size, args.steps)

    if args.save_out:
        args.save_out.parent.mkdir(parents=True, exist_ok=True)
        result.tofile(args.save_out)

    print(json.dumps(metrics))


if __name__ == "__main__":
    main()

