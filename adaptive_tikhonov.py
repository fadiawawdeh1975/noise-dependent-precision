"""Adaptive-precision Tikhonov regularization with a rigorous stopping test.

Solves (A'A + alpha^2 I) x = A'b, with alpha chosen by the discrepancy principle
||A x - b|| ~ tau * delta. The preconditioner starts in the cheapest storage format and
moves up only when a factorization fails or the measured rate is too slow.

Residual and misfit are computed in fp64. The stopping tests include a bound on their
rounding errors, so "certified" also holds for the computed numbers, not only in exact
arithmetic. The guarantee is relative to delta, which must bound the total data error.

fp16 and bfloat16 are simulated (inputs and result rounded, sums in fp32), so this file shows
accuracy and format choice, not speed. Needs numpy and scipy.
"""
import numpy as np
from scipy.linalg import eigh, lapack

FORMATS = ("bf16", "fp16", "fp32", "fp64")


def to_bf16(x):
    """Round float32 to bfloat16 (nearest, ties to even), kept in float32."""
    i = np.asarray(x, np.float32).view(np.uint32)
    i = (i + np.uint32(0x7FFF) + ((i >> np.uint32(16)) & np.uint32(1))) & np.uint32(0xFFFF0000)
    return i.view(np.float32)


def gram(A, fmt):
    """A'A with inputs and result stored in fmt. Sums are in fp32 (fp64 for fp64)."""
    A = A.toarray() if hasattr(A, "toarray") else A
    if fmt == "fp64":
        return A.T @ A
    if fmt == "fp32":
        B = A.astype(np.float32)
        return B.T @ B
    if fmt == "bf16":
        B = to_bf16(np.ascontiguousarray(A, dtype=np.float32))
        return to_bf16(np.ascontiguousarray(B.T @ B))
    if fmt == "fp16":  # a power-of-two scaling uses the narrow range of fp16
        s = 2.0 ** np.floor(0.5 * np.log2(2.0**13 / np.max(np.sum(A * A, axis=0))))
        B = (A * s).astype(np.float16).astype(np.float32)
        return (B.T @ B).astype(np.float16).astype(np.float32) / np.float32(s * s)
    raise ValueError(fmt)


def abs_norm_bound(A):
    """||A||_1 ||A||_inf, an upper bound for || |A| ||_2^2."""
    a = abs(A)
    return float(np.max(a.sum(axis=0)) * np.max(a.sum(axis=1)))


def solve(A, b, delta, **options):
    """Return x and a dict with status, alpha2, final format, counts and the switches.

    A: dense array or scipy sparse matrix. Scale A (and b, delta with it) so that ||A||_2 is
    about 1. delta: bound on the total data error ||b - A x_true||, model error included.

    info["status"] is one of
      "certified"           residual test and discrepancy test both passed; iteration and
                            rounding error is at most eps*delta/(2*alpha)
      "target_not_reached"  the misfit is still too large at alpha2_min; info["norm_needed"]
                            bounds ||y|| from below for every y with misfit <= tau*delta
      "refinement_failed"   the last format failed at this alpha; x is not certified
      "alpha_limit"         max_alphas values were tried without meeting the target
    """
    n = A.shape[1]
    At = A.T.tocsr() if hasattr(A, "tocsr") else A.T

    def factor(G, a2, fmt):
        T = np.float64 if fmt == "fp64" else np.float32
        chol, back = (lapack.dpotrf, lapack.dpotrs) if T is np.float64 else (lapack.spotrf, lapack.spotrs)
        M = np.array(G, dtype=T, order="F")
        M[np.diag_indices(n)] += T(a2)                 # alpha^2 is added in the working precision
        R, fail = chol(M, lower=0, overwrite_a=1)
        if fail or not np.isfinite(R).all():
            return None
        return lambda r: back(R, r.astype(T), lower=0)[0].astype(float)

    return adaptive(lambda x: A @ x, lambda y: At @ y, b, delta, np.zeros(n), lambda f: gram(A, f), factor,
                    sum(A.shape), abs_norm_bound(A), **options)


def solve_separable(A1, A2, b, delta, **options):
    """The same for X -> A1 X A2', with b and X stored as matrices."""
    def build(fmt):
        T = np.float64 if fmt == "fp64" else np.float32
        return [eigh(gram(Ai, fmt).astype(T), driver="evd") for Ai in (A1, A2)]

    def factor(S, a2, fmt):
        (l1, Q1), (l2, Q2) = S
        D = np.outer(l1, l2) + l1.dtype.type(a2)
        if D.min() <= 0:
            return None
        return lambda r: (Q1 @ ((Q1.T @ r.astype(D.dtype) @ Q2) / D) @ Q2.T).astype(float)

    return adaptive(lambda X: A1 @ X @ A2.T, lambda Y: A1.T @ Y @ A2, b, delta,
                    np.zeros((A1.shape[1], A2.shape[1])), build, factor,
                    sum(A1.shape) + sum(A2.shape), abs_norm_bound(A1) * abs_norm_bound(A2), **options)


def adaptive(op, opT, b, delta, x, build, factor, size, B, ladder=FORMATS, tau=1.1, eps=0.1,
             kappa=0.02, max_steps=30, alpha2_start=0.1, alpha2_min=1e-8, max_alphas=60, rate_log=None):
    """The algorithm for any operator. size: m + n (roundings per entry in A and A'); B >= || |A| ||_2^2.

    rate_log: optional list that receives (format, alpha^2, step, measured rate)."""
    if not tau - kappa - eps / 4 > 1:
        raise ValueError("need tau - kappa - eps/4 > 1")
    norm = np.linalg.norm
    g, root = 1.01 * (size + 10) * 2.0**-53, np.sqrt(B)
    level, store = 0, None
    info = dict(status="alpha_limit", steps=0, factorizations=0, switches=[], max_residual_error=0.0)

    def residual(x, a2):
        """r, its norm, and a bound on the rounding error of r and of the norm."""
        s = b - op(x)
        r = opT(s) - a2 * x
        size_r = norm(r)
        return r, size_r, g * (root * norm(s) + (B + a2) * norm(x) + size_r)

    def solve_at(a2, x):
        nonlocal level, store
        tol = eps * np.sqrt(a2) * delta / 2            # certified: ||x - x_alpha|| <= ||r||/alpha^2
        r, size_r, err = residual(x, a2)
        while True:
            fmt = ladder[level]
            if store is None:
                store = build(fmt)
            apply = factor(store, a2, fmt)
            info["factorizations"] += 1
            reason = "factorization failed"
            if apply is not None:
                # best = iterate with the smallest residual norm at this alpha, starting vector included
                best, previous, k = (size_r, x, r, err), None, 0
                while True:
                    if size_r + err <= tol:
                        info["max_residual_error"] = max(info["max_residual_error"], err / tol)
                        return x, True
                    d = apply(r)
                    energy = np.sqrt(max(np.vdot(r, d), 0.0))  # ||r|| in the M^{-1} norm
                    if previous:
                        q = energy / previous          # lower bound on the true rate (exact arithmetic)
                        goal = tol - err
                        if rate_log is not None:
                            rate_log.append((fmt, a2, k, q))
                        left = (np.inf if q >= 1 or goal <= 0
                                else np.log(size_r / goal) / -np.log(max(q, 1e-300)))
                        if k + left > max_steps:
                            reason = f"measured rate {q:.2f}"
                            break
                    previous = energy
                    x = x + d
                    r, size_r, err = residual(x, a2)
                    k += 1
                    info["steps"] += 1
                    if size_r < best[0]:
                        best = (size_r, x, r, err)
                size_r, x, r, err = best
            if level + 1 == len(ladder):
                return x, False
            info["switches"].append((fmt, ladder[level + 1], a2, reason))
            level += 1
            store = None

    a2, low, high = max(alpha2_start, alpha2_min), None, None
    for _ in range(max_alphas):
        used = a2
        x, good = solve_at(a2, x)
        if not good:
            info["status"] = "refinement_failed"
            break
        f = norm(b - op(x))
        err_f = g * (root * norm(x) + f)               # bound on the rounding error of f
        if abs(f - tau * delta) + err_f <= kappa * delta:
            info["status"] = "certified"
            break
        if f > tau * delta:
            high = (np.log(a2), np.log(f / delta))
        else:
            low = (np.log(a2), np.log(f / delta))
        if low is None:
            if a2 <= alpha2_min:
                info["status"] = "target_not_reached"
                f_low = max(f - err_f - eps * delta / 4, 0.0)     # below the misfit of x_alpha
                x_low = max(norm(x) - eps * delta / (2 * np.sqrt(a2)), 0.0)  # below ||x_alpha||
                info["norm_needed"] = float(np.sqrt(max(x_low**2 + (f_low**2 - (tau * delta) ** 2) / a2, 0.0)))
                break
            a2 = max(a2 / 4, alpha2_min)
        elif high is None:
            a2 *= 4
        else:
            w = (np.log(tau) - low[1]) / (high[1] - low[1])
            a2 = float(np.exp(low[0] + min(max(w, 0.1), 0.9) * (high[0] - low[0])))
    info.update(alpha2=used, format=ladder[level])
    return x, info


if __name__ == "__main__":
    n = 512
    t = (np.arange(n) + 0.5) / n
    A = 0.25 / n * (0.0625 + (t[:, None] - t) ** 2) ** -1.5
    A /= np.linalg.norm(A, 2)
    x_true = np.sin(np.pi * t) + 0.5 * np.sin(2 * np.pi * t)
    for noise in (0.05, 0.01, 1e-3, 1e-4):
        e = np.random.default_rng(0).standard_normal(n)
        e *= noise * np.linalg.norm(A @ x_true) / np.linalg.norm(e)
        x, info = solve(A, A @ x_true + e, np.linalg.norm(e))
        err = np.linalg.norm(x - x_true) / np.linalg.norm(x_true)
        print(f"noise {noise:g}: format {info['format']}, alpha^2 {info['alpha2']:.1e}, "
              f"steps {info['steps']}, error {err:.3f}, {info['status']}")
