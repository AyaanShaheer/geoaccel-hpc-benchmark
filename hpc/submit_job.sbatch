#!/bin/bash
#SBATCH --job-name=geoaccel-bench
#SBATCH --partition=gpu
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=16G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x-%j.out
#SBATCH --error=logs/%x-%j.err

set -euo pipefail
mkdir -p logs

echo "=== Job Provenance ==="
echo "Job ID:     ${SLURM_JOB_ID:-local}"
echo "Node:       $(hostname)"
echo "Date (UTC): $(date -u +%Y-%m-%dT%H:%M:%SZ)"
echo "CPUs:       ${SLURM_CPUS_PER_TASK:-4}"
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OMP_PROC_BIND=close
export OMP_PLACES=cores

CONTAINER="${CONTAINER:-geoaccel.sif}"
TAG="slurm_${SLURM_JOB_ID:-local}"

if [[ -f "${CONTAINER}" ]] && command -v apptainer >/dev/null 2>&1; then
    echo "Running inside Apptainer container: ${CONTAINER}"
    apptainer exec --nv "${CONTAINER}" \
        python3 /opt/geoaccel/benchmarks/run_all.py --tag "${TAG}" --sizes 512 1024 2048 4096 8192
    apptainer exec --nv "${CONTAINER}" \
        python3 /opt/geoaccel/src/llm_inference_bench.py --tag "${TAG}" --model Qwen/Qwen2.5-1.5B-Instruct
else
    echo "Apptainer image not found; falling back to local build"
    make all
    python3 benchmarks/run_all.py --tag "${TAG}" --sizes 512 1024 2048 4096 8192
    python3 src/llm_inference_bench.py --tag "${TAG}"
fi