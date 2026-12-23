"""Figure 4, Section 7.8: the measured walnut scan."""
import pandas as pd
from common import DATA, LADDERS, np, out_dir, sl, walnut, walnut_image
from adaptive_tikhonov import gram, solve


def refinement_steps(G, fmt, a, A, b, x_alpha):
    """Steps until the iterate is within 1e-4 of the exact Tikhonov solution (at most 50)."""
    T = np.float64 if fmt == "fp64" else np.float32
    M = np.array(G, dtype=T, order="F")
    M[np.diag_indices(len(M))] += T(a)
    R, info = sl.lapack.spotrf(M, lower=0, overwrite_a=1)
    if info or not np.isfinite(R).all():
        return np.inf
    x, g = np.zeros(len(M)), A.T @ b
    for k in range(1, 51):
        x = x + sl.lapack.spotrs(R, (g - A.T @ (A @ x) - a * x).astype(T), lower=0)[0]
        e = np.linalg.norm(x - x_alpha) / np.linalg.norm(x_alpha)
        if e < 1e-4:
            return k
        if not e < 1e6:
            break
    return np.inf


def neighbour_correlation(r, shape):
    R = r.reshape(shape, order="F")
    return np.sum(R[1:] * R[:-1]) / np.sum(R * R), np.sum(R[:, 1:] * R[:, :-1]) / np.sum(R * R)


def detector_noise():
    """Relative noise in b from second differences of neighbouring raw pixels, 28 pixels per bin."""
    import scipy.io as sio
    raw = sio.loadmat(DATA / "FullSizeSinograms.mat")["sinogram120"].astype(float)
    d = (raw[2:] - 2 * raw[1:-1] + raw[:-2]) / np.sqrt(6)
    sigma = 1.4826 * np.median(abs(d))
    m = sio.loadmat(DATA / "Data82.mat")["m"]
    return np.linalg.norm(sigma / np.sqrt(28) / raw.reshape(82, 28, 120).mean(1)) / np.linalg.norm(m)


if __name__ == "__main__":
    arg = out_dir(__doc__)
    A, b, shape = walnut()
    m, n = A.shape
    nrm, nb = np.linalg.norm, np.linalg.norm(b)
    lam, V = sl.eigh((A.T @ A).toarray(), driver="evd")
    c = V.T @ (A.T @ b)
    x_alpha = lambda a: V @ (c / (lam + a))

    # total data-error level
    r = b - A @ (V @ (c / lam))
    ls = nrm(r) / nb
    along_detector, along_angle = neighbour_correlation(r - r.mean(), shape)
    level = dict(least_squares_residual=ls, white_error_estimate=ls * np.sqrt(m / (m - n)), correlation_detector=along_detector,
                 correlation_angle=along_angle)
    if (DATA / "FullSizeSinograms.mat").exists():
        level["detector_noise"] = detector_noise()
    pd.DataFrame([level]).to_csv(arg.out / "walnut_error_level.csv", index=False)
    print(level)

    # reference image, orientation by correlation, intensity by a straight-line fit
    ref, x0, best = walnut_image().reshape(82, 28, 82, 28).mean((1, 3)), x_alpha(0.01).reshape(82, 82, order="F"), None
    for k in range(4):
        for Z in (np.rot90(ref, k), np.rot90(ref, k)[:, ::-1]):
            q = np.corrcoef(Z.ravel(), x0.ravel())[0, 1]
            if best is None or q > best[0]:
                best = (q, Z)
    ref = best[1]

    def error(x):
        z = np.polyval(np.polyfit(ref.ravel(order="F"), x, 1), ref.ravel(order="F"))
        return nrm(x - z) / nrm(z)

    # sweep over alpha
    dense, rows = A.toarray(), []
    grams = {f: gram(dense, f) for f in ("bf16", "fp16", "fp32")}
    for j, a in enumerate(10.0 ** np.arange(-1, -8.01, -0.25)):
        xa = x_alpha(a)
        row = dict(alpha2=a, error=error(xa), gcv=nrm(b - A @ xa) ** 2 / (m - np.sum(lam / (lam + a))) ** 2)
        if j % 2 == 0:
            row.update({f: refinement_steps(G, f, a, A, b, xa) for f, G in grams.items()})
        rows.append(row)
    S = pd.DataFrame(rows)
    S.to_csv(arg.out / "walnut_sweep.csv", index=False)
    print("smallest error at alpha^2 =", S.alpha2[S.error.idxmin()], "| GCV selects", S.alpha2[S.gcv.idxmin()])

    # Algorithm 1 for several error levels
    rows = []
    for d in (0.0448, 0.024, 0.03, 0.06, 0.0014):
        for method in ("adaptive", "fp64 only"):
            x, i = solve(A, b, d * nb, ladder=LADDERS[method])
            xa = x_alpha(i["alpha2"])
            rows.append(dict(delta=d, method=method, status=i["status"], format=i["format"], alpha2=i["alpha2"], steps=i["steps"],
                             alphas=i["factorizations"] - len(i["switches"]), error=error(x), distance_to_exact=nrm(x - xa) / nrm(xa),
                             norm_over_b=nrm(x) / nb, norm_needed_over_b=i.get("norm_needed", np.nan) / nb))
            print(rows[-1], flush=True)
            if d == 0.0448:
                np.save(arg.out / f"walnut_{method.split()[0]}.npy", x.reshape(82, 82, order="F"))
    np.save(arg.out / "walnut_reference.npy", ref)
    pd.DataFrame(rows).to_csv(arg.out / "walnut_runs.csv", index=False)
