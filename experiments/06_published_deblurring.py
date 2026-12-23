"""Table 3, Section 7.5: fit of the blur width and refinement with fixed alpha, compared with Nagy and Onisk."""
import pandas as pd
from common import add_noise, blur_factor, hubble, np, out_dir, sl
from adaptive_tikhonov import gram

# (alpha^2, noise): mean error of iterates 3 to 10 in fp64, from arXiv:2409.08335v3
PUBLISHED = {(1e-2, 0.01): 0.2620, (1e-2, 0.05): 0.2628, (1e-3, 0.01): 0.2468, (1e-3, 0.05): 0.2561}


def fp64_errors(X, y, half_width):
    A = blur_factor(y, half_width=half_width)
    lam, Q = sl.eigh(A.T @ A)
    out = []
    for a, noise in PUBLISHED:
        b, _ = add_noise(A @ X @ A.T, noise, 1)
        Z = Q @ ((Q.T @ (A.T @ b @ A) @ Q) / (np.outer(lam, lam) + a)) @ Q.T
        out.append(np.linalg.norm(Z - X) / np.linalg.norm(X))
    return np.array(out)


if __name__ == "__main__":
    arg = out_dir(__doc__)
    X, target, fit = hubble(), np.array(list(PUBLISHED.values())), []
    for half in (None, 15):                         # full kernel, and the 31 x 31 kernel
        for y in (2, 4, 6, *np.arange(5, 16.01, 0.25)):
            fit.append(dict(kernel="full" if half is None else "31x31", y=y, largest_gap=abs(fp64_errors(X, y, half) - target).max()))
    F = pd.DataFrame(fit).drop_duplicates()
    F.to_csv(arg.out / "blur_width_fit.csv", index=False)
    print(F.loc[F.groupby("kernel").largest_gap.idxmin()].to_string(index=False))

    A, rows = blur_factor(8.5, half_width=15), []
    for a, noise in PUBLISHED:
        b, _ = add_noise(A @ X @ A.T, noise, 1)
        for f in ("bf16", "fp16", "fp32", "fp64"):
            G = gram(A, f)
            lam, Q = sl.eigh(G.astype(np.float64 if f == "fp64" else np.float32), driver="evd")
            D = np.outer(lam, lam) + lam.dtype.type(a)
            Z, err = np.zeros_like(X), []
            if D.min() > 0:
                for _ in range(10):
                    r = A.T @ (b - A @ Z @ A.T) @ A - a * Z
                    Z = Z + (Q @ ((Q.T @ r.astype(Q.dtype) @ Q) / D) @ Q.T).astype(float)
                    err.append(np.linalg.norm(Z - X) / np.linalg.norm(X))
            rows.append(dict(alpha2=a, noise=noise, storage=f, mean=np.mean(err[2:]) if err else np.nan, std=np.std(err[2:], ddof=1) if err else np.nan))
    T = pd.DataFrame(rows)
    T.to_csv(arg.out / "fixed_alpha_deblurring.csv", index=False)
    print(T.to_string(index=False))
