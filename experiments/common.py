"""Test problems, low-precision Gram matrices and helpers shared by the experiments."""
import argparse
import ctypes
import sys
from pathlib import Path

import numpy as np
import scipy.linalg as sl
import scipy.sparse as sp

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
sys.path.insert(0, str(ROOT))

U = {"bf16": 2.0**-8, "fp16": 2.0**-11, "fp32": 2.0**-24, "fp64": 2.0**-53}
LADDERS = {"adaptive": ("bf16", "fp16", "fp32", "fp64"), "bf16 only": ("bf16",), "fp16 only": ("fp16",),
           "fp32 only": ("fp32",), "fp64 only": ("fp64",)}
FOUR = ("spectra", "gravity", "shaw", "tomography")
_P, _L = ctypes.c_void_p, ctypes.c_long


def out_dir(description):
    """Command line shared by all scripts: --out DIR (default: new_results, so results/ is never overwritten)."""
    p = argparse.ArgumentParser(description=description)
    p.add_argument("--out", type=Path, default=ROOT / "new_results")
    p.add_argument("--max-n", type=int, default=10**9, help="skip problems with more unknowns than this")
    a = p.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    return a


# ---------------------------------------------------------------- low precision
_lib = None


def lib():
    global _lib
    if _lib is None:
        path = ROOT / "src" / "liblowprec.so"
        if not path.exists():
            sys.exit("Compile the kernels first: python src/build.py")
        _lib = ctypes.CDLL(str(path))
        _lib.chol_h.restype = _lib.chol_b.restype = _L
    return _lib


def _ptr(X):
    return X.ctypes.data_as(_P)


def store(X, fmt):
    """Round to the storage format. bfloat16 values are held in float32."""
    if fmt == "fp16":
        with np.errstate(over="ignore"):
            return np.ascontiguousarray(X.astype(np.float16))
    Y = np.array(X, dtype=np.float32, order="C")
    lib().round_b(_ptr(Y), _L(Y.size))
    return Y


def scale(A, fmt="fp16"):
    """Power of two s such that the largest diagonal entry of s^2 A'A is at most 2^13 (fp16 only)."""
    return 2.0 ** np.floor(0.5 * np.log2(2.0**13 / np.max(np.sum(A * A, 0)))) if fmt == "fp16" else 1.0


def gram(A, fmt, sums, s=1.0):
    """Gram matrix of s*A, stored in fmt. sums: 'fp32', 'block' (32 rows) or 'sequential' in fmt itself."""
    B = store(A * s, fmt)
    m, n = B.shape
    if sums == "fp32":
        D = B.astype(np.float32)
        return store(D.T @ D, fmt)
    G = np.zeros((n, n), B.dtype)
    f = lib().gram_h if fmt == "fp16" else lib().gram_b
    f(_ptr(B), _ptr(G), _L(m), _L(n), _L(32 if sums == "block" else 0))
    return G


def low_cholesky(M, fmt):
    """Cholesky factorization with every operation in fmt. Returns (R, info)."""
    R = M.copy()
    info = (lib().chol_h if fmt == "fp16" else lib().chol_b)(_ptr(R), _L(len(R)))
    return R, info


def depth(m, sums):
    """Largest number d of roundings that affect one product."""
    return 32 + int(np.ceil(m / 32)) - 1 if sums == "block" else m


def gamma(d, us):
    return d * us / (1 - d * us) if d * us < 1 else np.inf


# ---------------------------------------------------------------- test problems
def _parallel_beam(N, n_angles, weight=0.5):
    """Parallel-beam rays with bilinear sampling, unit pixels, step 1/2. Returns a sparse matrix."""
    s = np.linspace(-N / 2, N / 2, 2 * N + 1)
    r = np.arange(N) - (N - 1) / 2
    R, C, V = [], [], []
    for a in range(n_angles):
        th = np.pi * a / n_angles
        X = r[:, None] * np.cos(th) - s * np.sin(th) + (N - 1) / 2
        Y = r[:, None] * np.sin(th) + s * np.cos(th) + (N - 1) / 2
        _bilinear(X, Y, N, a * N, weight, R, C, V)
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(n_angles * N, N * N))


def _bilinear(X, Y, N, first_row, weight, R, C, V):
    i, j = np.floor(X).astype(int), np.floor(Y).astype(int)
    fx, fy = X - i, Y - j
    rows = np.broadcast_to((first_row + np.arange(X.shape[0]))[:, None], X.shape)
    for di, dj, w in ((0, 0, (1 - fx) * (1 - fy)), (1, 0, fx * (1 - fy)), (0, 1, (1 - fx) * fy), (1, 1, fx * fy)):
        I, J = i + di, j + dj
        ok = (I >= 0) & (I < N) & (J >= 0) & (J < N)
        R.append(rows[ok])
        C.append((J * N + I)[ok])
        V.append(weight * w[ok])


def ellipse_phantom(N):
    y, x = np.mgrid[-1:1:N * 1j, -1:1:N * 1j]
    im = (((x / 0.7) ** 2 + (y / 0.9) ** 2 < 1) * 1.0 - 0.6 * ((x / 0.55) ** 2 + (y / 0.75) ** 2 < 1)
          + 0.5 * (((x - 0.2) / 0.15) ** 2 + ((y - 0.1) / 0.25) ** 2 < 1)
          + 0.3 * (((x + 0.25) / 0.2) ** 2 + ((y + 0.2) / 0.15) ** 2 < 1))
    return im.ravel()


def norm2(A, iterations=300):
    """Spectral norm by power iteration, started from the vector of ones."""
    v = np.ones(A.shape[1])
    for _ in range(iterations):
        v = A.T @ (A @ v)
        q = np.linalg.norm(v)
        v /= q
    return np.sqrt(q)


def problem(name, n):
    """Return (A, x) with ||A||_2 = 1 up to the power iteration. Tomography rounds n to a square."""
    if name == "tomography":
        N = int(round(np.sqrt(n)))
        A, x = _parallel_beam(N, int(1.5 * N)).toarray(), ellipse_phantom(N)
    elif name == "spectra":                         # Gaussian blur of width 2, as in Nagy and Onisk
        i = np.arange(n)
        A = np.exp(-((i[:, None] - i) ** 2) / 8.0) / (2 * np.sqrt(2 * np.pi))
        j = i % 64
        x = sum(a * np.exp(-((j - c) ** 2) / (2 * w**2)) for a, c, w in ((1, 15, 2), (0.6, 25, 3), (0.8, 40, 1.5), (0.4, 50, 4)))
    elif name == "gravity":
        t = (np.arange(n) + 0.5) / n
        d = 0.25
        A = d / n * (d * d + (t[:, None] - t) ** 2) ** -1.5
        x = np.sin(np.pi * t) + 0.5 * np.sin(2 * np.pi * t)
    elif name == "shaw":
        h = np.pi / n
        t = -np.pi / 2 + (np.arange(n) + 0.5) * h
        S, T = np.meshgrid(t, t, indexing="ij")
        A = h * (np.cos(S) + np.cos(T)) ** 2 * np.sinc(np.sin(S) + np.sin(T)) ** 2
        x = 2 * np.exp(-6 * (t - 0.8) ** 2) + np.exp(-2 * (t + 0.5) ** 2)
    elif name == "signed":                          # entries of both signs, singular values exp(-12 i/n)
        r = np.random.default_rng(5)
        Q, _ = np.linalg.qr(r.standard_normal((n, n)))
        W, _ = np.linalg.qr(r.standard_normal((n, n)))
        return (Q * np.exp(-np.arange(n) / n * 12)) @ W.T, np.ones(n)
    else:
        raise ValueError(name)
    return np.ascontiguousarray(A / norm2(A)), x


def add_noise(b0, level, seed):
    """b0 plus Gaussian noise of relative norm level, and the norm of the noise."""
    e = np.random.default_rng(seed).standard_normal(b0.shape)
    e *= level * np.linalg.norm(b0) / np.linalg.norm(e)
    return b0 + e, np.linalg.norm(e)


def discrepancy_alpha2(lam, c, bb, target, lo=-12.0):
    """alpha^2 with ||A x_alpha - b|| = target, from the eigenvalues of A'A and c = V'A'b."""
    hi = 1.0
    for _ in range(50):
        q = (lo + hi) / 2
        a = 10**q
        if bb - np.sum(c * c * (lam + 2 * a) / (lam + a) ** 2) > target**2:
            hi = q
        else:
            lo = q
    return 10**lo


# ---------------------------------------------------------------- deblurring
def blur_factor(y, n=256, half_width=None):
    """One-dimensional factor of the IR Tools Gaussian blur of width y, zero boundary conditions."""
    i = np.arange(n)[:, None] - np.arange(n)
    if half_width is None:
        s = np.arange(n) - n // 2
        half_width = n // 2 - 1
    else:
        s = np.arange(-half_width, half_width + 1)
    return np.where(abs(i) <= half_width, np.exp(-(i**2) / y**2) / np.exp(-(s**2) / y**2).sum(), 0)


def need(name, hint):
    path = DATA / name
    if not path.exists():
        sys.exit(f"Missing {path}. {hint} See data/README.md.")
    return path


def hubble():
    from PIL import Image
    from scipy.ndimage import map_coordinates
    im = np.asarray(Image.open(need("HSTgray.jpg", "It is part of IR Tools.")), float)
    t = np.linspace(0, 511, 256)
    im = map_coordinates(im, np.meshgrid(t, t, indexing="ij"), order=1)
    return im / im.max()


# ---------------------------------------------------------------- Shepp-Logan data with photon noise
_ELLIPSES = [(1, .69, .92, 0, 0, 0), (-.8, .6624, .874, 0, -.0184, 0), (-.2, .11, .31, .22, 0, -18),
             (-.2, .16, .41, -.22, 0, 18), (.1, .21, .25, 0, .35, 0), (.1, .046, .046, 0, .1, 0),
             (.1, .046, .046, 0, -.1, 0), (.1, .046, .023, -.08, -.605, 0), (.1, .023, .023, 0, -.606, 0),
             (.1, .023, .046, .06, -.605, 0)]
GEOMETRIES = {"full (180 views)": np.arange(180) * np.pi / 180,
              "limited (120 views, 120 deg)": np.arange(120) * np.pi / 180,
              "sparse (45 views)": np.arange(45) * np.pi / 45}


def shepp_logan(N, sub=8):
    """Pixel averages of the phantom."""
    c = (np.arange(N * sub) + 0.5) / (N * sub) * 2 - 1
    X, Y = np.meshgrid(c, c)
    Z = np.zeros_like(X)
    for v, a, b, x, y, deg in _ELLIPSES:
        p = np.deg2rad(deg)
        u = (X - x) * np.cos(p) + (Y - y) * np.sin(p)
        w = -(X - x) * np.sin(p) + (Y - y) * np.cos(p)
        Z += v * ((u / a) ** 2 + (w / b) ** 2 <= 1)
    return Z.reshape(N, sub, N, sub).mean((1, 3))


def line_integrals(theta, s):
    """Exact line integrals of the continuous phantom."""
    out = np.zeros((len(theta), len(s)))
    for v, a, b, x, y, deg in _ELLIPSES:
        g = theta - np.deg2rad(deg)
        r2 = (a * np.cos(g)) ** 2 + (b * np.sin(g)) ** 2
        t = s[None] - (x * np.cos(theta) + y * np.sin(theta))[:, None]
        out += v * 2 * a * b / r2[:, None] * np.sqrt(np.maximum(r2[:, None] - t**2, 0))
    return out


def projector(N, theta, s):
    q = np.linspace(-1.42, 1.42, 3 * N)
    R, C, V = [], [], []
    for a, t in enumerate(theta):
        X = (s[:, None] * np.cos(t) - q * np.sin(t) + 1) * N / 2 - 0.5
        Y = (s[:, None] * np.sin(t) + q * np.cos(t) + 1) * N / 2 - 0.5
        _bilinear(X, Y, N, a * len(s), q[1] - q[0], R, C, V)
    return sp.csr_matrix((np.concatenate(V), (np.concatenate(R), np.concatenate(C))), shape=(len(theta) * len(s), N * N))


# ---------------------------------------------------------------- walnut
def walnut():
    """Scaled system matrix (sparse), data vector and sinogram shape of the 82 x 82 problem."""
    import scipy.io as sio
    D = sio.loadmat(need("Data82.mat", "Download it from Zenodo."))
    A = sp.csr_matrix(D["A"]).astype(float)
    H = (A.T @ A).toarray()
    top = sl.eigh(H, eigvals_only=True, subset_by_index=[len(H) - 1, len(H) - 1])[0]
    return (A / np.sqrt(top)).tocsr(), D["m"].astype(float).ravel(order="F"), D["m"].shape


def walnut_image():
    import scipy.io as sio
    return sio.loadmat(need("GroundTruthReconstruction.mat", "Download it from Zenodo."))["FBP1200"].astype(float)
