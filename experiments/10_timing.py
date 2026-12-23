"""Table 5, Section 7.9: computing times. Needs a CPU with Intel AMX (bfloat16) for the bfloat16 kernel.

The timed solver is the version used for the paper. It is Algorithm 1 without eta_r and eta_f in the tests.
Times depend on the machine; results/timing.csv was measured on two cores of an Intel Xeon at 2.3 GHz.
"""
import ctypes
import sys
import time

import pandas as pd
from common import _parallel_beam, _ptr, _L, ROOT, ellipse_phantom, norm2, np, out_dir, sl
from adaptive_tikhonov import gram, to_bf16

FULL, FP32 = ("bf16", "fp16", "fp32", "fp64"), ("fp32", "fp64")


def load_amx():
    path = ROOT / "src" / "libamx.so"
    if not path.exists():
        sys.exit("src/libamx.so is missing: this CPU has no AMX, or src/build.py was not run.")
    amx = ctypes.CDLL(str(path))
    if not amx.amx_ok():
        sys.exit("The operating system refused access to AMX.")
    return amx


def make_gram(A, fmt):
    """bfloat16 on AMX (upper triangle only, which is all that LAPACK reads); other formats as in adaptive_tikhonov."""
    if fmt != "bf16":
        return gram(A, fmt)
    B = np.ascontiguousarray(A, dtype=np.float32)
    G = np.zeros((A.shape[1],) * 2, np.float32)
    AMX.syrk_amx(_ptr(B), _ptr(G), _L(B.shape[0]), _L(B.shape[1]))
    return to_bf16(G)


def solve(A, b, delta, ladder, tau=1.1, eps=0.1, kappa=0.02, max_steps=30, a=0.1):
    n, g = A.shape[1], A.T @ b
    x, level, G, info = np.zeros(n), 0, None, dict(steps=0, ok=False)
    low = high = None
    for _ in range(60):
        tol, r, done = eps * np.sqrt(a) * delta / 2, g - (A.T @ (A @ x) + a * x), False
        while not done:
            fmt = ladder[level]
            T = np.float64 if fmt == "fp64" else np.float32
            chol, back = (sl.lapack.dpotrf, sl.lapack.dpotrs) if fmt == "fp64" else (sl.lapack.spotrf, sl.lapack.spotrs)
            if G is None:
                G = make_gram(A, fmt)
            M = np.array(G, dtype=T, order="F")
            M[np.diag_indices(n)] += T(a)
            R, bad = chol(M, lower=0, overwrite_a=1)
            if not bad and np.isfinite(R).all():
                best, old, k = (np.linalg.norm(r), x, r), None, 0
                while True:
                    size = np.linalg.norm(r)
                    if size <= tol:
                        done = True
                        break
                    d = back(R, r.astype(T), lower=0)[0].astype(float)
                    energy = np.sqrt(max(r @ d, 0))
                    if old:
                        q = energy / old
                        if k + (np.inf if q >= 1 else np.log(size / tol) / -np.log(max(q, 1e-300))) > max_steps:
                            break
                    old, x = energy, x + d
                    r = g - (A.T @ (A @ x) + a * x)
                    k += 1
                    info["steps"] += 1
                    if np.linalg.norm(r) < best[0]:
                        best = (np.linalg.norm(r), x, r)
                if not done:
                    _, x, r = best
            if not done:
                if level + 1 == len(ladder):
                    return x, dict(info, alpha2=a, format=fmt)
                level, G = level + 1, None
        misfit = np.linalg.norm(b - A @ x) / delta
        if abs(misfit - tau) <= kappa:
            info["ok"] = True
            break
        if misfit > tau:
            high = (np.log(a), np.log(misfit))
        else:
            low = (np.log(a), np.log(misfit))
        if low is None:
            a /= 4
        elif high is None:
            a *= 4
        else:
            w = (np.log(tau) - low[1]) / (high[1] - low[1])
            a = np.exp(low[0] + min(max(w, 0.1), 0.9) * (high[0] - low[0]))
    return x, dict(info, alpha2=a, format=ladder[level])


def hybrid(A, b, delta, tau=1.1, eps=0.1, kmax=400):
    """Golub-Kahan bidiagonalization with full reorthogonalization and Tikhonov on the projected problem."""
    m, n = A.shape
    W, V, B = np.zeros((kmax + 1, m)), np.zeros((kmax + 1, n)), np.zeros((kmax + 1, kmax))
    beta = np.linalg.norm(b)
    W[0] = b / beta
    v = A.T @ W[0]
    al = np.linalg.norm(v)
    V[0] = v / al
    for k in range(1, kmax + 1):
        B[k - 1, k - 1] = al
        w = A @ V[k - 1] - al * W[k - 1]
        w -= W[:k].T @ (W[:k] @ w)
        bt = np.linalg.norm(w)
        W[k], B[k, k - 1] = w / bt, bt
        v = A.T @ W[k] - bt * V[k - 1]
        v -= V[:k].T @ (V[:k] @ v)
        al = np.linalg.norm(v)
        V[k] = v / al
        P, s, Q = np.linalg.svd(B[:k + 1, :k])
        c = beta * P[0]
        misfit = lambda a: np.sqrt(np.sum((a / (s * s + a) * c[:k]) ** 2) + c[k] ** 2) / delta
        if misfit(0.0) >= tau:
            continue
        lo, hi = -16.0, 1.0
        for _ in range(50):
            q = (lo + hi) / 2
            lo, hi = (lo, q) if misfit(10**q) > tau else (q, hi)
        a = 10**lo
        y = Q.T @ (s / (s * s + a) * c[:k])
        if al * abs(B[k, k - 1] * y[k - 1]) <= eps * np.sqrt(a) * delta / 2:
            return V[:k].T @ y, dict(ok=True, alpha2=a, steps=k)
    return V[:k].T @ y, dict(ok=False, alpha2=a, steps=k)


def block_solve(A, B, deltas, a, fmt):
    """All right-hand sides at one alpha: one factorization, block refinement, every column tested."""
    M = np.array(make_gram(A, fmt), dtype=np.float32, order="F")
    M[np.diag_indices(len(M))] += np.float32(a)
    R, _ = sl.lapack.spotrf(M, lower=0, overwrite_a=1)
    g = A.T @ B
    X, r, k = np.zeros_like(g), g, 0
    while (np.linalg.norm(r, axis=0) > 0.05 * np.sqrt(a) * deltas).any() and k < 40:
        X += sl.lapack.spotrs(R, np.asfortranarray(r, dtype=np.float32), lower=0)[0]
        r = g - (A.T @ (A @ X) + a * X)
        k += 1
    return X, k


def timed(f):
    t = time.perf_counter()
    r = f()
    return r, time.perf_counter() - t


if __name__ == "__main__":
    arg = out_dir(__doc__)
    AMX = load_amx()
    rows, x0 = [], ellipse_phantom(64)
    for angles in (96, 256):
        A = _parallel_beam(64, angles).toarray()
        A /= norm2(A, 100)
        m, b0 = len(A), A @ x0
        H, t1 = timed(lambda: A.T @ A)
        _, t2 = timed(lambda: sl.eigh(H, driver="evd"))
        rows.append(dict(m=m, method="fp64 eigendecomposition (once)", rhs=1, seconds=t1 + t2))
        for noise in (0.05, 0.01, 0.001):
            E = np.random.default_rng(11).standard_normal((m, 100))
            E *= noise * np.linalg.norm(b0) / np.linalg.norm(E, axis=0)
            b, delta = b0 + E[:, 0], np.linalg.norm(E[:, 0])
            runs = {"Algorithm 1": lambda: solve(A, b, delta, FULL), "fp32 + refinement": lambda: solve(A, b, delta, FP32),
                    "Krylov": lambda: hybrid(A, b, delta)}
            T, last = {k: [] for k in runs}, {}
            for _ in range(3):
                for name, f in runs.items():
                    last[name], t = timed(f)
                    T[name].append(t)
            for name in runs:
                rows.append(dict(m=m, noise=noise, method=name, rhs=1, seconds=np.median(T[name]), low=min(T[name]), high=max(T[name]),
                                 format=last[name][1].get("format", "fp64"), steps=last[name][1]["steps"]))
            _, t5 = timed(lambda: [hybrid(A, b0 + E[:, j], np.linalg.norm(E[:, j])) for j in range(1, 6)])
            for count in (10, 100):
                Bs, ds = b0[:, None] + E[:, :count], np.linalg.norm(E[:, :count], axis=0)
                for name, fmt in (("Algorithm 1", last["Algorithm 1"][1]["format"]), ("fp32 + refinement", "fp32")):
                    (X, k), t = timed(lambda: block_solve(A, Bs, ds, last["Algorithm 1"][1]["alpha2"], fmt))
                    misfit = np.linalg.norm(Bs - A @ X, axis=0) / ds
                    rows.append(dict(m=m, noise=noise, method=name, rhs=count, seconds=np.median(T[name]) + t, format=fmt, steps=k,
                                     misfit_min=misfit.min(), misfit_max=misfit.max()))
                rows.append(dict(m=m, noise=noise, method="Krylov", rhs=count, seconds=np.median(T["Krylov"]) + t5 / 5 * (count - 1), format="fp64"))
            pd.DataFrame(rows).to_csv(arg.out / "timing.csv", index=False)
            print(m, noise, {k: round(np.median(v), 2) for k, v in T.items()}, flush=True)
