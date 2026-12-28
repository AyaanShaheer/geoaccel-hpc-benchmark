# ==============================================================================
# Stage 1: Builder (Compiles portable C++/OpenMP and CUDA C++ binaries)
# ==============================================================================
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /src
COPY Makefile ./
COPY src/ ./src/

# Drop -march=native so the CPU binary stays portable across HPC/cloud x86_64 nodes
RUN make CXXFLAGS="-O3 -fopenmp -std=c++17 -Wall -Wextra" all

# ==============================================================================
# Stage 2: Runtime (Slimmer CUDA runtime image without nvcc/g++ build toolchain)
# ==============================================================================
FROM nvidia/cuda:12.8.1-runtime-ubuntu24.04 AS runtime

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1 \
    PYTHONPATH=/workspace/geoaccel \
    LD_LIBRARY_PATH=/usr/local/cuda/nvvm/lib64:/usr/local/cuda/lib64

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 \
    python3-pip \
    libgomp1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/geoaccel

# Install Python deps first for Docker layer caching
COPY requirements-cpu.txt requirements-gpu.txt ./
RUN pip3 install --no-cache-dir --index-url https://download.pytorch.org/whl/cu128 torch && \
    pip3 install --no-cache-dir -r requirements-gpu.txt "cupy-cuda12x[ctk]" "cuda-bindings<13"

# Copy compiled binaries + NVVM/libdevice (needed by Numba CUDA JIT) from builder
COPY --from=builder /src/build ./build
COPY --from=builder /usr/local/cuda/nvvm /usr/local/cuda/nvvm

# Copy project source, benchmarks, and tests
COPY pyproject.toml ./
COPY src/ ./src/
COPY benchmarks/ ./benchmarks/
COPY tests/ ./tests/

ENTRYPOINT ["python3", "benchmarks/run_all.py"]
CMD ["--tag", "container_gpu"]
