"""Table 2, Section 7.4: Algorithm 1 and fixed formats for different noise levels (88 runs, 5 methods each)."""
import pandas as pd
from common import FOUR, LADDERS, add_noise, blur_factor, hubble, np, out_dir, problem
from adaptive_tikhonov import abs_norm_bound, solve, solve_separable

NOISE = (0.05, 0.01, 0.001, 0.0001)
ORDER = ("bf16", "fp16", "fp32", "fp64")


def residual_error_80bit(A, b, x, a2, delta):
    """Actual error of the fp64 residual, as a share of the tolerance, from 80-bit arithmetic; and its bound."""
    LD, nrm = np.longdouble, np.linalg.norm
    tol = 0.05 * np.sqrt(a2) * delta
    s = b - A @ x
    r = A.T @ s - a2 * x
    AL, xl = A.astype(LD), x.astype(LD)
    rl = AL.T @ (b.astype(LD) - AL @ xl) - LD(a2) * xl
    B = abs_norm_bound(A)
    g = 1.01 * (sum(A.shape) + 10) * 2.0**-53
    bound = g * (np.sqrt(B) * nrm(s) + (B + a2) * nrm(x) + nrm(r))
    return float(nrm((r - rl).astype(float))) / tol, bound / tol


def record(rows, solver, args, x0, key):
    for method, ladder in LADDERS.items():
        log = []
        x, i = solver(*args, ladder=ladder, rate_log=log)
        pairs = [(p[3], q[3]) for p, q in zip(log, log[1:]) if p[:2] == q[:2] and q[2] == p[2] + 1]
        row = dict(**key, method=method, status=i["status"], format=i["format"], alpha2=i["alpha2"], steps=i["steps"],
                   factorizations=i["factorizations"], error=np.linalg.norm(x - x0) / np.linalg.norm(x0),
                   eta_r_over_tol=i["max_residual_error"], rate_pairs=len(pairs), rate_drop=max((1 - q / p for p, q in pairs), default=0.0))
        if method == "adaptive" and solver is solve and key["n"] == 1024 and key["draw"] == 0:
            row["true_r_over_tol"], row["bound_r_over_tol"] = residual_error_80bit(*args[:2], x, i["alpha2"], args[2])
        rows.append(row)


def summary(D):
    keys = ["problem", "n", "noise", "draw"]
    ad = D[D.method == "adaptive"]
    first = D[(D.method != "adaptive") & (D.status == "certified")].groupby(keys).format.agg(lambda f: min(f, key=ORDER.index))
    fp64 = D[D.method == "fp64 only"].set_index(keys).error
    ad = ad.set_index(keys)
    first, fp64 = first.reindex(ad.index), fp64.reindex(ad.index)
    print(len(ad), "runs, certified", int((ad.status == "certified").sum()), "| final = first sufficient fixed format",
          int((ad.format == first).sum()), "| largest change of the error against fp64", float(abs(ad.error / fp64 - 1).max()))
    print("largest eta_r / tolerance", ad.eta_r_over_tol.max(), "| rate pairs", ad.rate_pairs.sum(), "largest relative decrease", ad.rate_drop.max())
    if "true_r_over_tol" in ad:
        print("80-bit check: largest actual error / tolerance", ad.true_r_over_tol.max())
    print(ad.reset_index().groupby(["problem", "noise"]).agg(format=("format", lambda s: "/".join(sorted(set(s)))), alpha2=("alpha2", "median")).unstack())


if __name__ == "__main__":
    arg = out_dir(__doc__)
    rows = []
    for n, draws in ((1024, 3), (2025, 1)):
        for name in FOUR:
            if n > arg.max_n:
                continue
            A, x0 = problem(name, n)
            for noise in NOISE:
                for draw in range(draws):
                    b, delta = add_noise(A @ x0, noise, [n, draw, int(noise * 1e5)])
                    record(rows, solve, (A, b, delta), x0, dict(problem=name, n=n, noise=noise, draw=draw))
            pd.DataFrame(rows).to_csv(arg.out / "noise_and_format.csv", index=False)
            print(name, n, flush=True)
    X = hubble()
    for y, name in ((4, "deblurring medium"), (6, "deblurring severe")):
        A = blur_factor(y)
        for noise in NOISE:
            for draw in range(3):
                b, delta = add_noise(A @ X @ A.T, noise, [int(noise * 1e5), draw])
                record(rows, solve_separable, (A, A, b, delta), X, dict(problem=name, n=X.size, noise=noise, draw=draw))
        print(name, flush=True)
    D = pd.DataFrame(rows)
    D.to_csv(arg.out / "noise_and_format.csv", index=False)
    summary(D)
