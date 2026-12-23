"""Figure 1(a)-(c), Section 7.2: smallest alpha^2 for which refinement converges (Proposition 2).

The rounding when alpha^2 is added is left out, so M = G + alpha^2 I and 2M - H = 2G - A'A + alpha^2 I.
"""
import pandas as pd
from common import FOUR, U, gram, np, out_dir, problem, scale, sl, store

VARIANTS = [(f, s) for f in ("fp16", "bf16") for s in ("fp32", "block", "sequential")]


def critical_alpha2(S):
    """Smallest a with S + a I positive definite, to 1 percent, by Cholesky and bisection."""
    d = np.diag_indices(len(S))

    def ok(a):
        T = S.copy(order="F")
        T[d] += a
        return sl.lapack.dpotrf(T, lower=1, overwrite_a=1)[1] == 0

    hi = 2.0**-24
    if ok(hi):
        return hi
    while not ok(hi):
        hi *= 8
    lo = hi / 8
    while hi / lo > 1.01:
        mid = np.sqrt(lo * hi)
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return hi


def criterion_check():
    """Proposition 2 for the stored M, 64 cases with n = 256.

    M includes the rounding when alpha^2 is added. alpha^2 is 0.8 or 1.25 times the critical value, and
    2M - H is positive definite if and only if the spectral radius of I - inv(M) H is below 1.
    """
    cases = [(f, w, True) for f, w in VARIANTS] + [("fp16", "fp32", False), ("fp16", "sequential", False)]
    rows, eye = [], np.eye(256)
    for name in FOUR:
        A, _ = problem(name, 256)
        H = A.T @ A
        for fmt, sums, scaled in cases:             # scaled = False: fp16 without the range scaling s
            s = scale(A, fmt) if scaled else 1.0
            G = gram(A, fmt, sums, s).astype(float) / s**2
            a = critical_alpha2(2 * G - H)
            for factor in (0.8, 1.25):
                M = store((G + a * factor * eye) * s**2, fmt).astype(float) / s**2
                Ha = H + a * factor * eye
                rho = max(abs(np.linalg.eigvals(np.linalg.solve(M, M - Ha))))
                condition = np.linalg.eigvalsh(2 * M - Ha)[0] > 0
                rows.append(dict(problem=name, format=fmt, sums=sums, scaled=scaled, factor=factor, spectral_radius=rho,
                                 condition=condition, agrees=(rho < 1) == condition))
    return pd.DataFrame(rows)


def main():
    arg = out_dir(__doc__)
    T = criterion_check()
    T.to_csv(arg.out / "criterion_check.csv", index=False)
    print(f"criterion agrees with the spectral radius in {T.agrees.sum()} of {len(T)} cases with n = 256", flush=True)
    rows = []
    for name in FOUR:
        for n in (256, 529, 1024, 2025, 4096):
            if n > arg.max_n or (name == "spectra" and n > 2025):
                continue
            A, _ = problem(name, n)
            H = A.T @ A
            for fmt, sums in VARIANTS:
                s = scale(A, fmt)
                a = critical_alpha2(2 * (gram(A, fmt, sums, s).astype(float) / s**2) - H)
                rows.append(dict(problem=name, n=n, format=fmt, sums=sums, critical_alpha2=a, safe_u_over_alpha2=U[fmt] / a))
            pd.DataFrame(rows).to_csv(arg.out / "safe_range.csv", index=False)
            print(name, n, {f"{r['format']}/{r['sums']}": float(round(r["safe_u_over_alpha2"], 3)) for r in rows[-6:]}, flush=True)


if __name__ == "__main__":
    main()
