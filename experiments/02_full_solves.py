"""Figure 1(d), Section 7.2: full solves with an fp32 or a half-precision Cholesky factorization.

alpha comes from the discrepancy principle with tau = 1.01, and alpha^2 is added in half precision.
A run succeeds if within 50 steps the distance to x_alpha is at most 1 percent of its error.
"""
import pandas as pd
from common import FOUR, U, add_noise, discrepancy_alpha2, gram, low_cholesky, np, out_dir, problem, scale, sl, store


def steps_needed(A, b, a, R, target, x_alpha):
    y = np.zeros(A.shape[1])
    for k in range(1, 51):
        r = A.T @ (b - A @ y) - a * y
        y = y + sl.lapack.dpotrs(R, r, lower=0)[0]
        dist = np.linalg.norm(y - x_alpha)
        if not np.isfinite(dist) or dist > 1e6 * np.linalg.norm(x_alpha):
            return np.inf
        if dist <= target:
            return k
    return np.inf


def main():
    arg = out_dir(__doc__)
    rows = []
    for name in FOUR:
        for n in (256, 1024, 2025):
            if n > arg.max_n:
                continue
            A, x = problem(name, n)
            lam, V = sl.eigh(A.T @ A, driver="evd")
            lam = np.maximum(lam, 0)
            b0 = A @ x
            s = {f: scale(A, f) for f in ("fp16", "bf16")}
            grams = {(f, w): gram(A, f, w, s[f]).astype(float) for f in s for w in ("fp32", "sequential", "block")}
            for noise in (0.05, 0.01, 0.001):
                for draw in range(3):
                    b, delta = add_noise(b0, noise, [n, draw, int(noise * 1e4)])
                    c = V.T @ (A.T @ b)
                    a = discrepancy_alpha2(lam, c, b @ b, 1.01 * delta)
                    xa = V @ (c / (lam + a))
                    err = np.linalg.norm(xa - x)
                    prop11 = (0.01 * delta / np.linalg.norm(x)) ** 2          # Proposition 11 with mu = 0
                    for (f, w), G in grams.items():
                        M = G.copy()
                        M[np.diag_indices(n)] += s[f] ** 2 * a
                        M = store(M, f)
                        for chol in ("fp32", "half"):
                            R, info = sl.lapack.spotrf(M.astype(np.float32), lower=0) if chol == "fp32" else low_cholesky(M, f)
                            k = np.inf
                            if info == 0 and np.isfinite(R).all():
                                k = steps_needed(A, b, a, np.asfortranarray(np.triu(R).astype(float) / s[f]), 0.01 * err, xa)
                            rows.append(dict(problem=name, n=n, noise=noise, draw=draw, format=f, sums=w, cholesky=chol, alpha2=a,
                                             u_over_alpha2=U[f] / a, steps=k, error=err / np.linalg.norm(x), alpha2_over_prop11=a / prop11))
            pd.DataFrame(rows).to_csv(arg.out / "full_solves.csv", index=False)
            print(name, n, flush=True)
    D = pd.DataFrame(rows)
    D = D[(D.sums == "fp32") & (D.u_over_alpha2 < 10)]
    print(D.assign(ok=np.isfinite(D.steps)).groupby("cholesky").ok.agg(["sum", "size"]))


if __name__ == "__main__":
    main()
