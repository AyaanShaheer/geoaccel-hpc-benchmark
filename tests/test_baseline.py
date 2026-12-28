import numpy as np
from src.cpu_baseline import init_grid, run_simulation


def test_naive_matches_numpy():
    """Naive Python loops and vectorized NumPy must produce identical results."""
    u_naive, _ = run_simulation(n=64, steps=15, mode="naive")
    u_numpy, _ = run_simulation(n=64, steps=15, mode="numpy")

    max_err = float(np.max(np.abs(u_naive - u_numpy)))
    rmse = float(np.sqrt(np.mean((u_naive - u_numpy) ** 2)))
    assert max_err < 1e-4, f"Max absolute error too high: {max_err}"
    assert rmse < 1e-5, f"RMSE too high: {rmse}"


def test_boundaries_and_stability():
    """Dirichlet boundaries stay 0.0, values stay bounded, and diffusion dissipates energy."""
    u0 = init_grid(128)
    u, _ = run_simulation(n=128, steps=50, mode="numpy")
    assert np.all(u[0, :] == 0.0) and np.all(u[-1, :] == 0.0)
    assert np.all(u[:, 0] == 0.0) and np.all(u[:, -1] == 0.0)
    assert u.min() >= 0.0 and u.max() <= 100.0
    # Diffusion strictly reduces L2 energy even before heat hits the outer boundary
    assert float(np.sum(u.astype(np.float64) ** 2)) < float(np.sum(u0.astype(np.float64) ** 2))

    # On a smaller grid / longer run, total heat measurably leaks through Dirichlet boundaries
    u_small_0 = init_grid(32)
    u_small, _ = run_simulation(n=32, steps=100, mode="numpy")
    assert float(u_small.sum(dtype=np.float64)) < float(u_small_0.sum(dtype=np.float64))
