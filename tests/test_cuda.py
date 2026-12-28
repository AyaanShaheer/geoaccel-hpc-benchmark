
import subprocess
from pathlib import Path
import numpy as np
import pytest

pytestmark = pytest.mark.gpu
from src.cpu_baseline import run_simulation


@pytest.mark.parametrize("mode", ["naive", "shared"])
@pytest.mark.parametrize("n", [256, 300])
def test_cuda_matches_numpy(tmp_path: Path, mode: str, n: int):
    """Both CUDA kernels must match Python/NumPy reference within float32 tolerance."""
    steps = 50
    out_file = tmp_path / f"cuda_{mode}_{n}.bin"

    subprocess.run(
        [
            "./build/gpu_cuda",
            "--size", str(n),
            "--steps", str(steps),
            "--mode", mode,
            "--save-out", str(out_file),
        ],
        check=True,
    )

    u_gpu = np.fromfile(out_file, dtype=np.float32).reshape((n, n))
    u_numpy, _ = run_simulation(n=n, steps=steps, mode="numpy")

    max_err = float(np.max(np.abs(u_gpu - u_numpy)))
    rmse = float(np.sqrt(np.mean((u_gpu - u_numpy) ** 2)))
    assert max_err < 1e-4, f"CUDA ({mode}, n={n}) max error too high: {max_err}"
    assert rmse < 1e-5, f"CUDA ({mode}, n={n}) RMSE too high: {rmse}"

