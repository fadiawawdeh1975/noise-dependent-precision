"""Section 7.7: Shepp-Logan phantom with photon noise and a mismatch between phantom and grid (15 cases)."""
import pandas as pd
from common import GEOMETRIES, LADDERS, line_integrals, norm2, np, out_dir, projector, shepp_logan, sp
from adaptive_tikhonov import solve

if __name__ == "__main__":
    arg = out_dir(__doc__)
    x0, s, rows, nrm = shepp_logan(64).ravel(), np.linspace(-1, 1, 95), [], np.linalg.norm
    for geometry, theta in GEOMETRIES.items():
        P, exact = projector(64, theta, s), line_integrals(theta, s).ravel()
        mu = 3 / exact.max()
        for I0 in (1e3, 1e4, 1e5, 1e6, 1e7):
            counts = np.maximum(np.random.default_rng([int(I0), len(theta)]).poisson(I0 * np.exp(-mu * exact)), 1)
            b, w = -np.log(counts / I0) / mu, np.sqrt(counts) * mu
            A = sp.diags(w) @ P
            c = 1 / norm2(A, 200)
            A, bw = (A * c).tocsr(), w * b * c
            delta, photon = nrm(bw - A @ x0), w * (b - exact)
            split = dict(total=delta / nrm(bw), photon=nrm(photon) / nrm(w * b), mismatch=nrm(w * (exact - P @ x0)) / nrm(w * b), weighted_noise_std=photon.std())
            for method, ladder in LADDERS.items():
                x, i = solve(A, bw, delta, ladder=ladder)
                rows.append(dict(geometry=geometry, photons=I0, method=method, status=i["status"], format=i["format"], alpha2=i["alpha2"],
                                 steps=i["steps"], error=nrm(x - x0) / nrm(x0), eta_r_over_tol=i["max_residual_error"], **split))
        pd.DataFrame(rows).to_csv(arg.out / "photon_tomography.csv", index=False)
        print(geometry, flush=True)
    D = pd.DataFrame(rows)
    a, f = (D[D.method == m].reset_index() for m in ("adaptive", "fp64 only"))
    print("certified", (a.status == "certified").sum(), "formats", a.format.unique(), "| data error", a.total.min(), a.total.max(), "| mismatch", a.mismatch.min(),
          a.mismatch.max(), "| error", a.error.min(), a.error.max(), "| largest change against fp64", abs(a.error / f.error - 1).max())
