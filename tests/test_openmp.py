import subprocess
from pathlib import Path
import numpy as np
from src.cpu_baseline import run_simulation


def test_cpp_openmp_matches_numpy(tmp_path: Path):
    """Compiled C++/OpenMP grid must match Python/NumPy within float32 tolerance."""
    n, steps = 256, 50
    out_file = tmp_path / "cpp_out.bin"

    subprocess.run(
        ["./build/cpu_openmp", "--size", str(n), "--steps", str(steps), "--save-out", str(out_file)],
        check=True,
    )

    u_cpp = np.fromfile(out_file, dtype=np.float32).reshape((n, n))
    u_numpy, _ = run_simulation(n=n, steps=steps, mode="numpy")

    max_err = float(np.max(np.abs(u_cpp - u_numpy)))
    rmse = float(np.sqrt(np.mean((u_cpp - u_numpy) ** 2)))
    assert max_err < 1e-4, f"C++ vs NumPy max error too high: {max_err}"
    assert rmse < 1e-5, f"C++ vs NumPy RMSE too high: {rmse}"

