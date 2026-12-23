"""Table 1, Section 7.3: the bounds for the preconditioner, the probabilistic bound and the step count."""
import pandas as pd
from common import FOUR, U, add_noise, depth, discrepancy_alpha2, gamma, gram, np, out_dir, problem, scale, sl, store

XI = {"fp16": 2.0**-25, "bf16": 2.0**-134}          # largest absolute error caused by gradual underflow
P = 0.0025                                          # Theorem 12 holds with probability at least 1 - 2p = 99.5 percent


def sym_norm(E):
    e = sl.eigh((E + E.T) / 2, eigvals_only=True, driver="evd")
    return max(abs(e[0]), abs(e[-1]))


def tau_terms(A, K, u, ga):
    """tau_A and tau_G of Theorem 12 with u-hat = u."""
    m, n = A.shape
    L1, L2 = np.log((m + n) / P), np.log(2 * n / P)
    rA = np.sqrt(max((A * A).sum(0).max(), (A * A).sum(1).max()))
    rK = np.sqrt((K * K).sum(1).max())
    tA = u * (rA * np.sqrt(2 * L1) + 2 / 3 * abs(A).max() * L1)
    tG = u * (1 + ga) * (1 + u) ** 2 * (rK * np.sqrt(2 * L2) + 2 / 3 * K.max() * L2)
    return tA, tG


def preconditioner(arg):
    """Proposition 5 and, for sums in fp32, Theorem 12 as a formula for rounding to nearest."""
    rows = []
    for name in (*FOUR, "signed"):
        for n in (256, 1024, 2025):
            if n > arg.max_n:
                continue
            A, _ = problem(name, n)
            m = A.shape[0]
            top = lambda S: sl.eigh(S, eigvals_only=True, subset_by_index=[n - 1, n - 1])[0]
            A = A / np.sqrt(top(A.T @ A))
            H0, K = A.T @ A, abs(A).T @ abs(A)
            beta, dmax = top(K), H0.diagonal().max()
            for f in ("fp16", "bf16"):
                u, xi = U[f], XI[f]
                for sums in ("fp32", "block", "sequential"):
                    us = U["fp32"] if sums == "fp32" else u
                    ga = gamma(depth(m, sums), us)
                    row = dict(problem=name, m=m, n=n, format=f, sums=sums, beta=beta)
                    rows.append(row)
                    if not np.isfinite(ga):
                        continue                    # d u_s >= 1: no bound
                    again = u if sums == "fp32" else 0.0     # step 3 rounds only if the sums are in fp32
                    core = beta * (2 * u + u * u + (1 + u) ** 2 * (ga + again * (1 + ga)))
                    Phi = core + u * (1 + ga) * (1 + u) ** 3 * dmax
                    a = Phi / (0.25 - u)            # theta = 1/4 without Psi; alpha^2 is added in half precision
                    s = 2.0 ** np.floor(0.5 * np.log2(2.0**14 / (dmax + a))) if f == "fp16" else 1.0
                    xs = xi if sums != "fp32" else (0.0 if f == "fp16" else 2.0**-150)
                    chi, c = xi * np.sqrt(m * n) / s, (1 + u) * np.sqrt(beta)
                    Psi = (1 + again) * (1 + ga) * (2 * c * chi + chi**2 + m * n * xs / s**2) + (n * xi / s**2 if sums == "fp32" else 0)
                    G = gram(A, f, sums, s).astype(float)
                    M = store(G + a * s * s * np.eye(n), f).astype(float) / s**2
                    row.update(alpha2=a, Phi=Phi, Psi=Psi, bound=Phi + (1 + u) * Psi + u * a, measured=sym_norm(M - H0 - a * np.eye(n)),
                               guaranteed_u_over_alpha2=u * (0.5 - u) / (Phi + (1 + u) * Psi))
                    if sums == "fp32":
                        tA, tG = tau_terms(A, K, u, ga)
                        row.update(thm12_bound=2 * tA + tA**2 + tG + beta * ga * (1 + u) ** 2, thm12_measured=sym_norm(G / s**2 - H0),
                                   deterministic_part=core)
            print(name, n, flush=True)
    pd.DataFrame(rows).to_csv(arg.out / "bounds.csv", index=False)
    return pd.DataFrame(rows)


def stochastic_round(X, digits, rng):
    mant, ex = np.frexp(X)
    y = mant * 2.0**digits
    fl = np.floor(y)
    return np.ldexp((fl + (rng.random(X.shape) < y - fl)) / 2.0**digits, ex)


def stochastic(arg, trials=200):
    """Theorem 12 with stochastic rounding to 8 digits, sums exact; u-hat = 2u."""
    rows = []
    for name in ("spectra", "gravity", "tomography"):
        A, _ = problem(name, 256)
        A = A / np.linalg.norm(A, 2)
        H0, K = A.T @ A, abs(A).T @ abs(A)
        tA, tG = tau_terms(A, K, 2 * U["bf16"], 0.0)
        bound, rng = 2 * tA + tA**2 + tG, np.random.default_rng(3)
        for t in range(trials):
            B = stochastic_round(A, 8, rng)
            S = stochastic_round(B.T @ B, 8, rng)
            rows.append(dict(problem=name, trial=t, bound=bound, measured=sym_norm(np.triu(S) + np.triu(S, 1).T - H0)))
    pd.DataFrame(rows).to_csv(arg.out / "stochastic_rounding.csv", index=False)
    return pd.DataFrame(rows)


def step_count(arg, eps=0.1, n=1024):
    """Theorem 9 with the measured theta, which includes the fp32 factorization."""
    rows = []
    for name in FOUR:
        A, x = problem(name, n)
        A = A / np.linalg.norm(A, 2)
        H0 = A.T @ A
        lam, V = sl.eigh(H0, driver="evd")
        lam = np.maximum(lam, 0)
        for f in ("fp16", "bf16"):
            s = scale(A, f)
            G = gram(A, f, "fp32", s).astype(float)
            for noise in (0.05, 0.01, 0.001):
                b, delta = add_noise(A @ x, noise, int(noise * 1e4))
                c = V.T @ (A.T @ b)
                a = discrepancy_alpha2(lam, c, b @ b, 1.01 * delta)
                row = dict(problem=name, format=f, noise=noise, alpha2=a)
                rows.append(row)
                R, info = sl.lapack.spotrf(store(G + a * s * s * np.eye(n), f).astype(np.float32))
                if info:
                    continue
                R = np.asfortranarray(np.triu(R).astype(float) / s)
                w = 1 / np.sqrt(lam + a)
                row["theta"] = th = sym_norm((w[:, None] * (V.T @ (R.T @ R - H0 - a * np.eye(n)) @ V)) * w)
                if th >= 0.5:
                    continue                        # outside the theorem
                k = int(np.ceil(np.log(2 * np.linalg.norm(b) / (eps * delta)) / np.log((1 - th) / th)))
                xa, y, target = V @ (c / (lam + a)), np.zeros(n), eps * delta / (2 * np.sqrt(a))
                needed = None
                for it in range(1, k + 1):
                    y += sl.lapack.dpotrs(R, A.T @ (b - A @ y) - a * y, lower=0)[0]
                    if needed is None and np.linalg.norm(y - xa) <= target:
                        needed = it
                row.update(predicted=k, needed=needed, violated=np.linalg.norm(y - xa) > target)
    pd.DataFrame(rows).to_csv(arg.out / "step_count.csv", index=False)
    return pd.DataFrame(rows)


if __name__ == "__main__":
    arg = out_dir(__doc__)
    S = stochastic(arg)
    K = step_count(arg)
    B = preconditioner(arg)
    ok = B.dropna(subset=["bound"])
    print(ok.assign(ratio=ok.bound / ok.measured).groupby("sums").ratio.agg(["size", "min", "max"]))
    print("violations", int((ok.measured > ok.bound).sum()), "| stochastic", int((S.measured > S.bound).sum()), "of", len(S))
    k = K.dropna(subset=["predicted"])
    print("steps: tested", len(k), "violations", int(k.violated.astype(bool).sum()), "| predicted", k.predicted.min(), k.predicted.max(),
          "needed", k.needed.min(), k.needed.max())
