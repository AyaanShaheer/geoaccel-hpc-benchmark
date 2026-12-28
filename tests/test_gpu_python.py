import numpy as np
import pytest

pytestmark = pytest.mark.gpu
from src.cpu_baseline import run_simulation
from src.gpu_python import run_cupy, run_numba


@pytest.mark.parametrize("runner", [run_cupy, run_numba])
def test_python_gpu_matches_numpy(runner):
    """CuPy and Numba CUDA outputs must match CPU NumPy reference within float32 tolerance."""
    n, steps = 256, 50
    u_gpu, _ = runner(n=n, steps=steps)
    u_numpy, _ = run_simulation(n=n, steps=steps, mode="numpy")

    max_err = float(np.max(np.abs(u_gpu - u_numpy)))
    rmse = float(np.sqrt(np.mean((u_gpu - u_numpy) ** 2)))
    assert max_err < 1e-4, f"{runner.__name__} max error too high: {max_err}"
    assert rmse < 1e-5, f"{runner.__name__} RMSE too high: {rmse}"

