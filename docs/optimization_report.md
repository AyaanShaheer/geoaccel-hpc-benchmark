# GeoAccel Technical Optimization Report

**Author:** Ayaan Shaheer  
**Target Domain:** GPU-Accelerated Scientific Simulation & LLM Inference for Geoanthropology HPC Workflows  
**Verified Local Hardware:** NVIDIA GeForce RTX 3050 Laptop GPU (Ampere `sm_86`, 4 GB GDDR6) | WSL2 Ubuntu 24.04 | CUDA 12.0 (`nvcc`) / PyTorch `2.14.1+cu130` / Docker Multi-Stage CUDA `12.8.1` Runtime  

---

## 1. Executive Summary

This report evaluates end-to-end CPU-to-GPU acceleration across two representative research computing workloads:

1. **Structured-Grid PDE Simulation (2D Spatial Diffusion Stencil):** Across a `4096×4096` terrain grid (200 timesteps), a custom CUDA C++ kernel (`cuda_naive`) achieved **21,600 MLUPS**—delivering a **174.8× kernel speedup** (**145.6× end-to-end**, including PCIe transfers) over vectorized Python/NumPy (`123.6 MLUPS`) and a **13.3× speedup** over 4-thread C++/OpenMP (`1,623.2 MLUPS`). Within Python, writing a single fused **Numba CUDA** kernel reached **18,839 MLUPS** (**87.2% of compiled CUDA C++** and **8.3× faster than unfused CuPy array slicing**).
2. **LLM Batch Inference (`Qwen/Qwen2.5-0.5B-Instruct` on Geoanthropology Prompts):** Moving from CPU FP32 (`7.18 tok/s`) to GPU FP16 with `batch_size=4` increased throughput **16.1×** to **115.88 tok/s** while adding only **10.8 MB** of VRAM over `batch_size=1`. Applying 4-bit NF4 quantization cut peak VRAM by **53.4%** (`961.9 MB` → `448.0 MB`), but exposed the latency cost of on-the-fly dequantization on small models and minor qualitative text drift.
3. **Numerical & FAIR Reproducibility:** Every accelerated simulation backend passed strict numerical accuracy checks against the NumPy reference (`RMSE ≤ 1.39×10⁻⁷`, `Max Abs Error ≤ 7.63×10⁻⁶`), and all 11 automated tests verified cleanly both natively and inside a portable multi-stage Docker GPU container (`geoaccel:latest`).

---

## 2. Numerical Accuracy Verification

Before optimizing performance, all 6 accelerated backends were verified against the Python/NumPy `float32` baseline on a `512×512` grid over 100 timesteps (`α = 0.20`, Dirichlet zero-boundary conditions, deterministic Gaussian initial heat source).

| Backend | Grid Size | Steps | Max Abs Error | RMSE | Status |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `cpp_openmp_1t` | 512×512 | 100 | `7.629e-06` | `1.392e-07` | PASS |
| `cpp_openmp_max` | 512×512 | 100 | `7.629e-06` | `1.392e-07` | PASS |
| `python_cupy` | 512×512 | 100 | `7.704e-34` | `2.194e-36` | PASS |
| `python_numba` | 512×512 | 100 | `7.629e-06` | `1.392e-07` | PASS |
| `cuda_naive` | 512×512 | 100 | `7.629e-06` | `1.392e-07` | PASS |
| `cuda_shared` | 512×512 | 100 | `7.629e-06` | `1.392e-07` | PASS |

**Why does `python_cupy` match NumPy to `10⁻³⁴` while C++, Numba, and CUDA differ by `7.63×10⁻⁶`?**  
NumPy and CuPy evaluate each `+` and `*` in the 5-point stencil as separate IEEE-754 rounded operations. In contrast, GCC (`-O3`), Numba's NVVM backend, and NVCC contract the stencil update into hardware **Fused Multiply-Add (FMA)** instructions, performing one rounding step instead of two. On field values near `100.0`, this produces a ~1 ULP difference (`~7.6×10⁻⁶`)—meaning the compiled backends are actually slightly *more* accurate than unfused evaluation, while staying well within scientific `float32` tolerance.

---

## 3. Spatial Diffusion Scaling & Bottleneck Analysis

### 3.1 Throughput Scaling (`512×512` → `4096×4096`, 200 Timesteps)

Throughput is reported in **MLUPS** (Million Lattice Updates Per Second; higher is better).

| Backend | 512×512 (MLUPS) | 1024×1024 (MLUPS) | 2048×2048 (MLUPS) | 4096×4096 (MLUPS) | 4096² Kernel Time | 4096² End-to-End |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `python_numpy` | 212.60 | 304.09 | 196.06 | 123.56 | 27.1297 s | 27.1297 s |
| `cpp_openmp_1t` | 1,807.47 | 2,862.74 | 1,831.99 | 1,349.34 | 2.4843 s | 2.4843 s |
| `cpp_openmp_4t` | 5,575.80 | 8,135.41 | 3,195.86 | 1,623.23 | 2.0651 s | 2.0651 s |
| `python_cupy` | 1,440.95 | 2,099.36 | 2,233.39 | 2,262.81 | 1.4814 s | 1.5946 s |
| `python_numba` | 2,318.65 | 7,652.00 | 20,699.13 | 18,839.05 | 0.1779 s | 0.2665 s |
| `cuda_naive` | 13,994.71 | 19,964.84 | 21,317.78 | **21,599.94** | **0.1552 s** | **0.1863 s** |
| `cuda_shared` | 14,089.07 | 16,347.53 | 17,294.57 | 20,421.97 | 0.1641 s | 0.1966 s |

![2D Spatial Diffusion Scaling](../benchmarks/results/throughput_scaling_local_rtx3050.png)

### 3.2 Key Hardware Findings

1. **The CPU Cache Cliff (`1024²` → `4096²`):**  
   At `1024×1024`, the double-buffered `float32` grids occupy `8 MB`, fitting largely inside CPU L3 cache where 4 OpenMP threads scale `2.84×` over 1 thread (`8,135 MLUPS`). At `2048×2048` (`32 MB`) and `4096×4096` (`128 MB`), the working set spills to host DRAM. Throughput collapses by **80%** (`8,135` → `1,623 MLUPS`) and multi-threaded scaling drops to **`1.20×`** because a single core already saturates laptop memory bandwidth.

2. **Roofline Limit — Why `cuda_naive` Beats `cuda_shared` on Ampere:**  
   A 2D 5-point stencil performs ~6 FLOPs while reading at least 1 `float32` (with ideal neighbor reuse) and writing 1 `float32` per cell (8 bytes minimum), giving an arithmetic intensity of **≤ 0.75 FLOP/byte**—strictly memory-bandwidth-bound. At `21.60 GLUPS`, `cuda_naive` sustains **`~172.8 GB/s` of effective DRAM bandwidth** (~90% of the RTX 3050 Laptop GPU's `192 GB/s` peak). Because Ampere's hardware L1/L2 cache hierarchy already captures spatial stencil reuse transparently, manually staging tiles in shared memory (`cuda_shared`) adds `__syncthreads()` barriers and halo-loading branch overhead without reducing off-chip traffic, finishing ~5.5% slower (`20,422 MLUPS`).

3. **Kernel Fusion Matters More Than Language Choice (`Numba` vs. `CuPy`):**  
   High-level NumPy-style slicing in `python_cupy` plateaus at `2,263 MLUPS` because each arithmetic operator (`+`, `-`, `*`) launches a separate unfused GPU kernel and materializes intermediate arrays in VRAM every timestep. Writing a single fused `@cuda.jit` kernel in `python_numba` eliminates intermediate memory traffic entirely, jumping to **`20,699 MLUPS`** at `2048²` (**97.1% of CUDA C++**) and **`18,839 MLUPS`** at `4096²` (**87.2% of CUDA C++**).

4. **PCIe Transfer Amortization:**  
   At `4096×4096` over 200 steps, PCIe host-to-device and device-to-host copies take `31.1 ms`—**16.7%** of total runtime for `cuda_naive` (compared to **36.2%** at `512×512`). For iterative scientific simulations, keeping grid state resident on the GPU across timesteps is essential to avoid turning a compute speedup into a PCIe bottleneck.

![GPU Compute vs PCIe Breakdown](../benchmarks/results/gpu_breakdown_local_rtx3050.png)

---

## 4. PyTorch LLM Inference Benchmark

To evaluate GPU acceleration for AI/ML research workflows (e.g., automated extraction and summarization of geoanthropology literature and field notes), `Qwen/Qwen2.5-0.5B-Instruct` was benchmarked deterministically (`do_sample=False`, `max_new_tokens=64`) across CPU FP32, GPU FP16, and 4-bit NF4 double quantization (`bitsandbytes`).

| Mode | Device | Batch Size | Latency (s) | ms / Prompt | Throughput (tok/s) | Peak VRAM (MB) |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `cpu_fp32` | CPU | 1 | 8.9107 | 8,910.70 | 7.18 | — |
| `gpu_fp16` | RTX 3050 Laptop | 1 | 2.3190 | 2,319.04 | 27.60 | 961.9 |
| `gpu_fp16` | RTX 3050 Laptop | 4 | 2.2092 | 552.30 | **115.88** | 972.7 |
| `gpu_int4_nf4` | RTX 3050 Laptop | 1 | 2.7055 | 2,705.52 | 23.66 | **448.0** |
| `gpu_int4_nf4` | RTX 3050 Laptop | 4 | 3.4950 | 873.74 | 73.25 | 459.2 |

![LLM Inference Comparison](../benchmarks/results/llm_comparison_local_rtx3050.png)

### Key AI Workflow Findings

* **Batching Unlocks Decode Utilization:** Autoregressive token generation at `batch_size=1` is memory-bandwidth-bound (reading all model weights once per generated token). Increasing `batch_size` from `1` → `4` in `gpu_fp16` scaled throughput **4.20×** (`27.60` → `115.88 tok/s`, **16.1× faster than CPU**) with only **+10.8 MB (+1.1%)** extra VRAM.
* **Quantization Trade-Off (Memory Capacity vs. Small-Model Latency):** 4-bit NF4 reduced peak VRAM by **53.4%** (`961.9` → `448.0 MB`), but ran slower than FP16 (`73.25` vs. `115.88 tok/s` at `bs=4`). When a small model already fits comfortably in FP16 VRAM, NF4 dequantization kernels add overhead that outweighs memory-transfer savings. Quantization becomes a throughput and feasibility win on larger models (`7B+`) that approach or exceed FP16 VRAM capacity.
* **Qualitative Verification Is Mandatory:** `cpu_fp32` and `gpu_fp16` produced identical text on the Holocene monsoon prompt, while `gpu_int4_nf4` diverged slightly—reinforcing the need for domain-specific regression checks when deploying quantized LLMs in scientific pipelines.

---

## 5. Practical Decision Guide for Domain Scientists

| Scenario | Recommended Stack | Rationale |
| :--- | :--- | :--- |
| Small grids (`≤ 512²`) or rapid prototyping | Python/NumPy or C++/OpenMP | Fits in CPU cache; avoids GPU initialization & PCIe overhead |
| Medium–large Python simulations (`≥ 1024²`) | **Numba CUDA** (fused `@cuda.jit`) | ~87–97% of CUDA C++ speed while staying inside Python |
| Production HPC solvers / maximum portability | **CUDA C++** + Apptainer + Slurm | Peak hardware bandwidth, zero Python runtime overhead, clean multi-arch builds |
| Small LLMs (`≤ 3B`) that fit in FP16 VRAM | **PyTorch FP16 + batching** | Best tokens/sec and exact FP32-equivalent output quality |
| Large LLMs (`7B+`) on constrained GPUs | **4-bit NF4 (`bitsandbytes`)** | Cuts VRAM >50% to fit larger models or larger inference batches |

---

## 6. Cloud HPC Validation Plan (Pending AWS `g5.2xlarge` Quota)

To validate performance portability across GPU tiers and memory capacities, the identical benchmark suite and Slurm/container workflow are queued for execution on an **AWS `g5.2xlarge`** node (1× NVIDIA A10G, 24 GB VRAM, 8 vCPUs):

* **Spatial Diffusion:** Extend grid scaling to **`8192×8192`** (`512 MB` double-buffered working set) and compare A10G (`600 GB/s` bandwidth) against the RTX 3050 (`192 GB/s`).
* **LLM Scaling:** Benchmark **`Qwen/Qwen2.5-7B-Instruct`** (`~15 GB` FP16 vs. `~5.5 GB` 4-bit NF4 across `batch_size = 1, 4, 8`) to demonstrate the crossover point where 4-bit quantization unlocks higher batch throughput on datacenter GPUs.
