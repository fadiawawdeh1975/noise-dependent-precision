"""Fast checks, about ten seconds: python tests/test_quick.py (or pytest)."""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT), str(ROOT / "experiments")]
import common as c  # noqa: E402
from adaptive_tikhonov import solve, solve_separable  # noqa: E402


def step_by_step(B, dtype_round):
    """Sequential accumulation written out: the exact a*b + s, then one rounding per step."""
    G = np.zeros((B.shape[1],) * 2)
    for row in B.astype(np.longdouble):
        G = dtype_round(np.outer(row, row) + G.astype(np.longdouble)).astype(float)
    return G


def test_fp16_kernel():
    A, _ = c.problem("tomography", 64)
    s = c.scale(A)
    G = c.gram(A, "fp16", "sequential", s).astype(float)
    assert np.array_equal(G, step_by_step(c.store(A * s, "fp16"), lambda X: X.astype(np.float16)))


def test_certificate():
    for name in c.FOUR:
        A, x0 = c.problem(name, 256)
        for noise in (0.05, 0.001):
            b, delta = c.add_noise(A @ x0, noise, 0)
            x, i = solve(A, b, delta)
            exact = np.linalg.solve(A.T @ A + i["alpha2"] * np.eye(A.shape[1]), A.T @ b)
            assert i["status"] == "certified"
            assert np.linalg.norm(x - exact) <= 0.1 * delta / (2 * np.sqrt(i["alpha2"]))


def test_separable():
    A, X = c.blur_factor(4), np.outer(np.hanning(256), np.hanning(256))
    b, delta = c.add_noise(A @ X @ A.T, 0.01, 0)
    x, i = solve_separable(A, A, b, delta)
    assert i["status"] == "certified" and i["format"] == "bf16"


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f()
            print(k, "passed")
