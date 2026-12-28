FROM nvidia/cuda:12.6.3-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PIP_BREAK_SYSTEM_PACKAGES=1

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    python3 \
    python3-pip \
    python3-venv \
    git \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /workspace/geoaccel
COPY . .

RUN pip3 install --no-cache-dir -r requirements-gpu.txt torch cupy-cuda12x && \
    make clean && make all

ENTRYPOINT ["python3", "benchmarks/run_all.py"]
CMD ["--tag", "container_gpu"]