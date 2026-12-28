
# GeoAccel: GPU-Accelerated Scientific Simulation & LLM Inference Benchmark Suite

[![GeoAccel CI](https://github.com/AyaanShaheer/geoaccel-hpc-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/AyaanShaheer/geoaccel-hpc-benchmark/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![CUDA 12/13](https://img.shields.io/badge/CUDA-C%2B%2B%20%7C%20Numba%20%7C%20CuPy-76B900.svg)](src/gpu_cuda.cu)
[![FAIR4RS](https://img.shields.io/badge/FAIR-Citation%20Ready-orange.svg)](CITATION.cff)

**GeoAccel** is an end-to-end, FAIR-compliant Research Software Engineering (RSE) benchmark suite evaluating CPU-to-GPU acceleration across two core research computing domains:

1. **Structured-Grid PDE Simulation (2D Spatial Diffusion Stencil):** Compares **Python/NumPy**, **C++/OpenMP**, **CuPy**, **Numba CUDA**, and **CUDA C++ (naive & shared-memory tiled)** across grid scaling, effective memory bandwidth, PCIe transfer overhead, and numerical accuracy (`RMSE ≤ 1.39×10⁻⁷`).
2. **PyTorch LLM Inference for Geoanthropology Workflows:** Benchmarks deterministic batch inference on paleoclimate/geoanthropology prompts across **CPU FP32**, **GPU FP16**, and **4-bit NF4 quantization (`bitsandbytes`)**—measuring throughput, latency, peak VRAM, and qualitative output drift.
3. **HPC-Ready Reproducibility:** Packaged with a **multi-stage CUDA Docker container**, an **Apptainer (`.def`)** definition, a **Slurm (`.sbatch`)** job script, automated unit/numerical verification (`pytest`), and **GitHub Actions CI**.

---

## Key Results (NVIDIA RTX 3050 Laptop GPU — Ampere `sm_86`, 4 GB VRAM)

### 1. 2D Spatial Diffusion (`4096×4096` Grid, 200 Timesteps)

| Backend | Language / Stack | Kernel Time | End-to-End (incl. PCIe) | Throughput (MLUPS) | Speedup vs. NumPy | Accuracy vs. NumPy (`512²`) |
| :--- | :--- | ---: | ---: | ---: | ---: | :---: |
| `python_numpy` | Python (NumPy) | 27.130 s | 27.130 s | 123.6 | 1.0× | Reference |
| `cpp_openmp_1t` | C++17 (1 thread) | 2.484 s | 2.484 s | 1,349.3 | 10.9× | `RMSE 1.39e-07` (PASS) |
| `cpp_openmp_4t` | C++17 + OpenMP (4T) | 2.065 s | 2.065 s | 1,623.2 | 13.1× | `RMSE 1.39e-07` (PASS) |
| `python_cupy` | Python + CuPy (unfused) | 1.481 s | 1.595 s | 2,262.8 | 18.3× | `RMSE 2.19e-36` (PASS) |
| `python_numba` | Python + Numba `@cuda.jit` | 0.178 s | 0.267 s | 18,839.1 | 152.5× | `RMSE 1.39e-07` (PASS) |
| `cuda_shared` | CUDA C++ (Tiled Shared) | 0.164 s | 0.197 s | 20,422.0 | 165.3× | `RMSE 1.39e-07` (PASS) |
| **`cuda_naive`** | **CUDA C++ (Global / L2)** | **0.155 s** | **0.186 s** | **21,599.9** | **174.8×** | `RMSE 1.39e-07` (PASS) |

* **~90% Peak DRAM Bandwidth:** `cuda_naive` sustains `~172.8 GB/s` out of the RTX 3050's `192 GB/s` theoretical peak, showing why Ampere's hardware L1/L2 cache outperforms manual shared-memory tiling on a low-arithmetic-intensity 5-point stencil (`≤ 0.75 FLOP/byte`).
* **Kernel Fusion > Language Overhead:** Writing a single fused `@cuda.jit` kernel in **Numba** achieves **87.2% of compiled CUDA C++** and runs **8.3× faster than unfused CuPy array slicing**.

![2D Spatial Diffusion Scaling](benchmarks/results/throughput_scaling_local_rtx3050.png)

![GPU Compute vs PCIe Transfer Breakdown](benchmarks/results/gpu_breakdown_local_rtx3050.png)

---

### 2. PyTorch LLM Inference (`Qwen/Qwen2.5-0.5B-Instruct`, 64 New Tokens)

| Mode | Device | Batch Size | Throughput (tok/s) | Latency / Prompt | Peak VRAM | Speedup vs. CPU |
| :--- | :--- | :---: | ---: | ---: | ---: | ---: |
| `cpu_fp32` | CPU | 1 | 7.18 | 8,910.7 ms | — | 1.0× |
| `gpu_fp16` | RTX 3050 | 1 | 27.60 | 2,319.0 ms | 961.9 MB | 3.8× |
| **`gpu_fp16`** | **RTX 3050** | **4** | **115.88** | **552.3 ms** | **972.7 MB** | **16.1×** |
| `gpu_int4_nf4` | RTX 3050 | 1 | 23.66 | 2,705.5 ms | **448.0 MB** | 3.3× |
| `gpu_int4_nf4` | RTX 3050 | 4 | 73.25 | 873.7 ms | 459.2 MB | 10.2× |

* **Batching unlocks GPU decode utilization:** Moving from `batch_size=1` → `4` in FP16 scales throughput **4.2×** while adding just **10.8 MB (+1.1%)** of VRAM.
* **Quantization trade-off:** 4-bit NF4 cuts peak VRAM by **53.4%** (`961.9` → `448.0 MB`), though on a compact 0.5B model that already fits in VRAM, on-the-fly dequantization overhead reduces raw decode speed relative to FP16.

![LLM Inference Throughput vs VRAM](benchmarks/results/llm_comparison_local_rtx3050.png)

> **Full Architectural Analysis:** Read [`docs/optimization_report.md`](docs/optimization_report.md) for a deep dive into the CPU L3 cache cliff, Ampere roofline behavior, FMA floating-point divergence, PCIe amortization, and practical stack recommendations for domain scientists.

---

## Repository Structure

```text
geoaccel-hpc-benchmark/
├── .github/workflows/ci.yml     # Automated CPU build, pytest, and Slurm syntax CI
├── src/
│   ├── cpu_baseline.py          # Reference Python/NumPy 2D diffusion solver
│   ├── cpu_openmp.cpp           # C++17 + OpenMP multi-threaded solver
│   ├── gpu_cuda.cu              # CUDA C++ kernels (naive global & shared-memory tiled)
│   ├── gpu_python.py            # CuPy (unfused) & Numba CUDA (fused @cuda.jit) backends
│   └── llm_inference_bench.py   # PyTorch LLM benchmark (CPU FP32, GPU FP16, 4-bit NF4)
├── benchmarks/
│   ├── run_all.py               # Automated accuracy verification + multi-size scaling runner
│   ├── plot_results.py          # Scaling & PCIe breakdown Matplotlib generator
│   ├── plot_llm.py              # LLM throughput vs. VRAM comparison plotter
│   └── results/                 # Reproducible CSVs & high-DPI benchmark plots
├── tests/                       # 11 pytest suites (numerical accuracy, stability, unit tests)
├── hpc/
│   ├── Dockerfile               # Multi-stage CUDA 12.8 builder -> slim runtime image
│   ├── geoaccel.def             # Apptainer/Singularity definition for HPC clusters
│   └── submit_job.sbatch        # Slurm GPU batch script with provenance logging
├── docs/
│   └── optimization_report.md   # Hardware-grounded performance & optimization report
├── Makefile                     # Portable C++/OpenMP & multi-arch CUDA build system
├── pyproject.toml               # Pytest markers & Ruff configuration
├── CITATION.cff                 # FAIR4RS machine-readable software citation metadata
└── LICENSE                      # MIT License

```

---

## Reproducible Quickstart

### 1. Local Native Build & Verification

```bash
git clone [https://github.com/AyaanShaheer/geoaccel-hpc-benchmark.git](https://github.com/AyaanShaheer/geoaccel-hpc-benchmark.git)
cd geoaccel-hpc-benchmark

# Create environment and install dependencies (adjust PyTorch/CuPy wheel to your CUDA version)
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-gpu.txt torch cupy-cuda12x

# Compile C++/OpenMP and CUDA C++ binaries
make all

# Run full verification suite (11/11 tests on GPU; use `-m "not gpu"` on CPU-only machines)
pytest -v

# Run 2D diffusion benchmarks + generate charts
python3 benchmarks/run_all.py --tag local_gpu
python3 benchmarks/plot_results.py --tag local_gpu

# Run PyTorch LLM benchmark + generate chart
python3 src/llm_inference_bench.py --tag local_gpu
python3 benchmarks/plot_llm.py --tag local_gpu

```

### 2. Multi-Stage Docker GPU Container

```bash
docker build -f hpc/Dockerfile -t geoaccel:latest .

# Verify all 11 tests inside the container
docker run --rm --gpus all --entrypoint pytest geoaccel:latest -v

# Run full benchmark suite
docker run --rm --gpus all -v "$(pwd)/benchmarks/results:/workspace/geoaccel/benchmarks/results" \
  geoaccel:latest --tag container_gpu

```

### 3. Institutional HPC Cluster (Apptainer + Slurm)

```bash
# Build portable Apptainer image
apptainer build geoaccel.sif hpc/geoaccel.def

# Submit GPU job to Slurm
sbatch hpc/submit_job.sbatch

```

---

## Roadmap: Cloud Datacenter GPU Validation

* [x] Local workstation validation (RTX 3050 Laptop GPU, 11/11 tests native & containerized)
* [x] FAIR metadata (`CITATION.cff`, `LICENSE`), GitHub Actions CI, Apptainer & Slurm templates
* [ ] **AWS `g5.2xlarge` (NVIDIA A10G, 24 GB VRAM):** Scale 2D diffusion to `8192×8192` and benchmark `Qwen/Qwen2.5-7B-Instruct` (FP16 vs. 4-bit NF4 across `batch_size = 1, 4, 8`) to capture the datacenter bandwidth & large-model quantization crossover *(pending AWS G-instance vCPU quota approval)*.

---

## Citation

If you reference this benchmark suite or methodology, please cite it via GitHub's **"Cite this repository"** button or [`CITATION.cff`](CITATION.cff):

```bibtex
@software{shaheer2026geoaccel,
  author       = {Shaheer, Ayaan},
  title        = {GeoAccel: GPU-Accelerated Scientific Simulation & LLM Inference Benchmark Suite},
  version      = {0.1.0},
  year         = {2026},
  license      = {MIT},
  url          = {[https://github.com/AyaanShaheer/geoaccel-hpc-benchmark](https://github.com/AyaanShaheer/geoaccel-hpc-benchmark)}
```
