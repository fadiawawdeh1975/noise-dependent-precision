"""Table 4 and Figure 3, Section 7.6: deblurring with up to 4.2 million unknowns. Takes about half an hour."""
import pandas as pd
from common import LADDERS, add_noise, np, out_dir, sl, walnut_image
from scipy.linalg import toeplitz
from scipy.sparse.linalg import LinearOperator, eigs
from adaptive_tikhonov import gram, solve_separable


def factor(N):
    A = toeplitz(np.exp(-((np.arange(N) / (N / 64)) ** 2)))
    return A / np.linalg.norm(A, 2)


def spectral_radius(A, G, fmt, a2):
    """Spectral radius of I - inv(M) H for the separable preconditioner."""
    N = len(A)
    lam, Q = sl.eigh(gram(A, fmt).astype(float), driver="evd")
    D = np.outer(lam, lam) + a2
    if D.min() <= 0:
        return np.nan

    def mv(v):
        X = v.reshape(N, N)
        return (X - Q @ ((Q.T @ (G @ X @ G + a2 * X) @ Q) / D) @ Q.T).ravel()

    return abs(eigs(LinearOperator((N * N, N * N), matvec=mv, dtype=float), k=1, return_eigenvectors=False, tol=1e-2)[0])


if __name__ == "__main__":
    arg = out_dir(__doc__)
    full = walnut_image()
    c = (len(full) - 2048) // 2
    full = full[c:c + 2048, c:c + 2048]
    full = full / full.max()
    rows, radii, nrm = [], [], np.linalg.norm
    for N in (256, 512, 1024, 2048):
        if N * N > arg.max_n:
            continue
        X, A = full.reshape(N, 2048 // N, N, 2048 // N).mean((1, 3)), factor(N)
        G = A.T @ A
        lam, Q = sl.eigh(G, driver="evd")
        for noise in (0.05, 0.01, 1e-3, 1e-4):
            b, delta = add_noise(A @ X @ A.T, noise, N)
            for method, ladder in LADDERS.items():
                x, i = solve_separable(A, A, b, delta, ladder=ladder)
                a2 = i["alpha2"]
                exact = Q @ ((Q.T @ (A.T @ b @ A) @ Q) / (np.outer(lam, lam) + a2)) @ Q.T
                rows.append(dict(N=N, noise=noise, method=method, status=i["status"], format=i["format"], alpha2=a2, steps=i["steps"],
                                 error=nrm(x - X) / nrm(X), eta_r_over_tol=i["max_residual_error"],
                                 distance_over_certificate=nrm(x - exact) / (0.1 * delta / (2 * np.sqrt(a2)))))
                if N == 1024 and noise == 0.01 and method == "adaptive":
                    np.savez_compressed(arg.out / "large_deblurring_images.npz", true=X.astype("f4"), data=b.astype("f4"),
                                        adaptive=x.astype("f4"), difference=(x - exact).astype("f4"))
            print(N, noise, rows[-5]["format"], rows[-5]["steps"], round(rows[-5]["error"], 3), flush=True)
            pd.DataFrame(rows).to_csv(arg.out / "large_deblurring.csv", index=False)
        G[G < 1e-30] = 0                            # avoid slow subnormal arithmetic
        radii.append(dict(N=N, bf16_at_3p3em3=spectral_radius(A, G, "bf16", 3.3e-3), fp16_at_1p3em4=spectral_radius(A, G, "fp16", 1.3e-4)))
        pd.DataFrame(radii).to_csv(arg.out / "large_deblurring_radius.csv", index=False)
    print(pd.DataFrame(radii))
