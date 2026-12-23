"""Compare the numbers quoted in the paper with the tables in results/: python check_paper.py [--results DIR]"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
count = {"ok": 0, "FAIL": 0}


def check(what, value, paper, digits=None, upper=False, lower=False):
    """Equal after rounding to `digits` significant digits, or a one-sided bound."""
    v, p = np.atleast_1d(np.asarray(value, float)), np.atleast_1d(np.asarray(paper, float))
    if upper or lower:
        good = bool((v <= p).all() if upper else (v >= p).all())
    elif digits is None:
        good = bool((v == p).all())
    else:
        good = all(float(f"{a:.{digits - 1}e}") == float(f"{b:.{digits - 1}e}") for a, b in zip(v, p))
    state = "ok" if good else "FAIL"
    count[state] += 1
    print(f"{state:4s} {what}: {np.array2string(v, precision=4, max_line_width=200)} (paper {'<= ' if upper else '>= ' if lower else ''}{np.array2string(p, max_line_width=200)})")


def words(what, value, paper):
    state = "ok" if list(value) == list(paper) else "FAIL"
    count[state] += 1
    print(f"{state:4s} {what}: {' '.join(value)}")


def main(res):
    read = lambda name: pd.read_csv(res / (name + ".csv"))

    print("\nSection 7.1 and 7.2")
    T = read("underflow")
    sg = T.matrix == "signed"
    check("Psi/u, fp32 sums, nonnegative", T[~sg].fp32_sums.max(), 0.0021, upper=True)
    check("Psi/u, fp32 sums, signed", T[sg].fp32_sums.max(), 0.0072, upper=True)
    check("Psi/u, fp16 blocks", T.block_sums.max(), 0.0181, upper=True)
    check("Psi/u, fp16 sequential, n <= 1024", T[T.n <= 1024].sequential_sums.max(), 0.01, upper=True)
    C = read("safe_range")
    f = C[C.format == "fp16"]
    check("safe u/alpha^2, fp16, fp32 sums (minimum)", f[f.sums == "fp32"].safe_u_over_alpha2.min(), 3.6, 2)
    g = f[(f.sums == "sequential") & (f.problem == "gravity")].set_index("n").safe_u_over_alpha2
    check("gravity, one running total, n = 256 and 4096", [g[256], g[4096]], [0.83, 0.015], 2)
    check("safe u/alpha^2, bfloat16, fp32 sums (minimum)", C[(C.format == "bf16") & (C.sums == "fp32")].safe_u_over_alpha2.min(), 1.4, 2)
    for p, e in (("gravity", -0.38), ("shaw", -0.42)):
        q = f[(f.sums == "fp32") & (f.problem == p)]
        check(f"exponent of the critical alpha^2, {p}", np.polyfit(np.log(q.n), np.log(q.critical_alpha2), 1)[0], e, 2)
    Q = read("criterion_check")
    check("criterion of Proposition 2 against the spectral radius", [Q.agrees.sum(), len(Q)], [64, 64])
    F = read("full_solves")
    k = F[(F.sums == "fp32") & (F.u_over_alpha2 < 10)]
    for chol, good in (("fp32", 162), ("half", 70)):
        z = k[k.cholesky == chol]
        check(f"successful runs of 163, {chol} Cholesky", [np.isfinite(z.steps).sum(), len(z)], [good, 163])
    check("alpha^2 / bound of Proposition 11, orders of magnitude", np.round(np.log10([F.alpha2_over_prop11.min(), F.alpha2_over_prop11.max()])), [4, 7])

    print("\nTable 1")
    B = read("bounds")
    ok = B.dropna(subset=["bound"])
    ok = ok.assign(ratio=ok.bound / ok.measured)
    for s, n, lo, hi in (("fp32", 30, 7, 558), ("block", 30, 49, 869), ("sequential", 14, 36, 2283)):
        z = ok[ok.sums == s].ratio
        check(f"Proposition 5, {s}: cases, violations, ratios", [len(z), (z < 1).sum(), round(z.min()), round(z.max())], [n, 0, lo, hi])
    check("cases without a bound", B.bound.isna().sum(), 16)
    check("Psi/Phi", (ok.Psi / ok.Phi).max(), 0.01, upper=True)
    z = ok[(ok.sums == "fp32") & (ok.problem != "signed")].guaranteed_u_over_alpha2
    check("guaranteed u/alpha^2", [z.min(), z.max()], [0.147, 0.164], 3)
    z = ok[ok.sums == "fp32"]
    r = z.thm12_bound / z.thm12_measured
    check("Theorem 12, rounding to nearest: cases, violations, ratios", [len(r), (r < 1).sum(), round(r.min()), round(r.max())], [30, 0, 14, 168])
    less = (z.thm12_bound < z.deterministic_part).groupby(z.problem).sum()
    check("probabilistic bound smaller (gravity, shaw, signed, tomography, spectra), of 6",
          less[["gravity", "shaw", "signed", "tomography", "spectra"]], [6, 6, 6, 4, 0])
    S = read("stochastic_rounding")
    check("stochastic rounding: trials, violations", [len(S), (S.measured > S.bound).sum()], [600, 0])
    check("stochastic rounding: smallest ratio", np.floor((S.bound / S.measured).min()), 21)
    K = read("step_count")
    q = K.dropna(subset=["predicted"])
    check("step count: cases, outside, violations", [len(q), len(K) - len(q), (q.violated.astype(str) == "True").sum()], [18, 6, 0])
    check("steps predicted and needed", [q.predicted.min(), q.predicted.max(), q.needed.min(), q.needed.max()], [1, 20, 1, 3])

    print("\nTable 2 and Section 7.4")
    D, order = read("noise_and_format"), ["bf16", "fp16", "fp32", "fp64"]
    key = ["problem", "n", "noise", "draw"]
    ad = D[D.method == "adaptive"].set_index(key)
    first = D[(D.method != "adaptive") & (D.status == "certified")].groupby(key).format.agg(lambda v: min(v, key=order.index)).reindex(ad.index)
    e64 = D[D.method == "fp64 only"].set_index(key).error.reindex(ad.index)
    check("runs, certified, final = first sufficient format", [len(ad), (ad.status == "certified").sum(), (ad.format == first).sum()], [88] * 3)
    check("change of the error against fp64", abs(ad.error / e64 - 1).max(), 0.0071, 2)
    four = ad[~ad.index.get_level_values(0).str.startswith("deblurring")]
    check("rate pairs of the first four problems", four.rate_pairs.sum(), 82)
    check("largest decrease of the measured rate", ad.rate_drop.max(), 0)
    check("80-bit check of the residual: runs", ad.true_r_over_tol.count(), 16)
    check("80-bit check of the residual: error / tolerance", ad.true_r_over_tol.max(), 1.3e-9, upper=True)
    t = ad.reset_index()
    table2 = {"spectra": ("bf16 bf16 fp32 fp32", [2.5e-2, 4.4e-3, 3.7e-4, 2.9e-5]), "gravity": ("bf16 bf16 fp16 fp32", [1.5e-2, 2.7e-3, 1.9e-4, 1.3e-5]),
              "shaw": ("bf16 bf16 fp32 fp32", [8.2e-3, 1.2e-3, 2.8e-5, 2.0e-6]), "tomography": ("bf16 bf16 fp16 fp32", [1.3e-2, 2.2e-3, 1.3e-4, 4.0e-6]),
              "deblurring medium": ("bf16 bf16 fp16 fp32", [2.2e-2, 3.1e-3, 1.1e-4, 2.5e-6]), "deblurring severe": ("bf16 bf16 fp16 fp32", [1.9e-2, 2.6e-3, 9.8e-5, 1.5e-6])}
    for p, (fmt, a2) in table2.items():
        z = t[t.problem == p].groupby("noise")
        words(f"{p}, most frequent format", z.format.agg(lambda v: v.mode()[0])[::-1], fmt.split())
        check(f"{p}, median alpha^2", z.alpha2.median()[::-1], a2, 2)

    print("\nTable 3")
    W = read("blur_width_fit")
    for kernel, gap in (("full", 0.00054), ("31x31", 0.0024)):
        z = W[W.kernel == kernel]
        b = z.loc[z.largest_gap.idxmin()]
        check(f"{kernel} kernel: best width", b.y, 8.5)
        check(f"{kernel} kernel: largest gap", b.largest_gap, gap, 2)
    X = read("fixed_alpha_deblurring")
    X = X[X.noise == 0.01].set_index(["storage", "alpha2"])
    for s, a, mean, std in (("fp16", 1e-2, 0.2623, 5.3e-12), ("fp16", 1e-3, 0.2468, 4.7e-9), ("bf16", 1e-2, 0.2623, 1.3e-9), ("bf16", 1e-3, 0.2468, 1.4e-6)):
        check(f"{s}, alpha^2 = {a:g}: mean", X.loc[(s, a), "mean"], mean, 4)
        check(f"{s}, alpha^2 = {a:g}: std", X.loc[(s, a), "std"], std, 2)

    print("\nTable 4 and Section 7.6")
    L = read("large_deblurring")
    la = L[L.method == "adaptive"].set_index(["N", "noise"])
    first = L[(L.method != "adaptive") & (L.status == "certified")].groupby(["N", "noise"]).format.agg(lambda v: min(v, key=order.index)).reindex(la.index)
    check("certified, final = first sufficient format", [(la.status == "certified").sum(), (la.format == first).sum()], [16, 16])
    table4 = {256: ("bf16 bf16 fp32 fp32", [7, 10, 16, 22], [.139, .120, .104, .091]), 512: ("bf16 bf16 fp16 fp32", [6, 8, 12, 19], [.154, .140, .125, .114]),
              1024: ("bf16 bf16 fp16 fp32", [6, 9, 13, 20], [.167, .155, .142, .132]), 2048: ("bf16 bf16 fp16 fp32", [5, 8, 12, 19], [.178, .166, .154, .146])}
    for N, (fmt, steps, err) in table4.items():
        z = la.loc[N].sort_index(ascending=False)
        words(f"N = {N}, format", z.format, fmt.split())
        check(f"N = {N}, steps", z.steps, steps)
        check(f"N = {N}, error", z.error.round(3), err)
    e64 = L[L.method == "fp64 only"].set_index(["N", "noise"]).error
    check("change of the error against fp64", abs(la.error / e64 - 1).max(), 0.0028, 2)
    check("distance / certified bound", la.distance_over_certificate.max(), 0.54, 2)
    check("eta_r / tolerance", la.eta_r_over_tol.max(), 1.6e-4, upper=True)
    R = read("large_deblurring_radius")
    check("spectral radius, bfloat16", R.bf16_at_3p3em3.round(2), [0.23, 0.22, 0.15, 0.14])
    check("spectral radius, fp16", R.fp16_at_1p3em4.round(2), [1.02, 2.25, 0.78, 0.61])

    print("\nSection 7.7")
    P = read("photon_tomography")
    a, f = (P[P.method == m].reset_index() for m in ("adaptive", "fp64 only"))
    check("runs certified in bfloat16", ((a.status == "certified") & (a.format == "bf16")).sum(), 15)
    check("total data error, percent", 100 * np.array([a.total.min(), a.total.max()]), [9.2, 11.3], 2)
    check("mismatch, percent", np.round(100 * np.array([a.mismatch.min(), a.mismatch.max()])), [9, 10])
    check("photon noise, percent", 100 * np.array([a.photon.max(), a.photon.min()]), [5, 0.05], 1)
    check("reconstruction error, percent", np.round(100 * np.array([a.error.min(), a.error.max()])), [28, 48])
    check("change of the error against fp64", abs(a.error / f.error - 1).max(), 0.00012, upper=True)
    check("weighted noise std", np.round([a.weighted_noise_std.min(), a.weighted_noise_std.max()], 2), [0.99, 1.03])
    check("eta_r / tolerance in the 103 runs", max(a.eta_r_over_tol.max(), ad.eta_r_over_tol.max()), 1.4e-4, upper=True)

    print("\nSection 7.8")
    E, W, V = read("walnut_error_level").iloc[0], read("walnut_runs"), read("walnut_sweep")
    check("least-squares residual, estimate, detector noise, percent", 100 * E[["least_squares_residual", "white_error_estimate", "detector_noise"]].astype(float), [2.52, 4.48, 0.144], 3)
    check("correlation along angle and detector", E[["correlation_angle", "correlation_detector"]].astype(float), [0.52, 0.53], 2)
    w = W[W.method == "adaptive"].set_index("delta")
    words("status", w.status, ["certified"] * 4 + ["target_not_reached"])
    words("format", w.format, ["bf16"] * 4 + ["fp32"])
    check("alpha^2, steps, values of alpha", w.loc[0.0448, ["alpha2", "steps", "alphas"]].astype(float), [0.0083, 6, 6], 2)
    check("errors at 4.48, 2.4, 3 and 6 percent", w.error.iloc[:4].round(2), [0.19, 0.57, 0.19, 0.22])
    check("norm needed for the unattainable target", w.loc[0.0014, "norm_needed_over_b"], 251, lower=True)
    check("best alpha^2 and GCV", [V.alpha2[V.error.idxmin()], V.alpha2[V.gcv.idxmin()]], [0.0056, 0.0018], 2)

    print("\nTable 5")
    T = read("timing")
    paper = {(6144, .05): (2.5, 3.1, .20, 3.7, 4.6, 19), (6144, .01): (3.6, 4.0, .42, 5.0, 5.6, 41), (6144, .001): (3.8, 4.1, 1.4, 5.9, 5.7, 138),
             (16384, .05): (3.5, 4.3, .59, 5.6, 7.6, 56), (16384, .01): (2.9, 3.9, 1.4, 5.8, 6.6, 138), (16384, .001): (4.3, 4.7, 4.7, 10.5, 7.9, 466)}
    for (m, noise), row in paper.items():
        z = T[(T.m == m) & (T.noise == noise)].set_index(["rhs", "method"]).seconds
        v = [z[(r, k)] for r in (1, 100) for k in ("Algorithm 1", "fp32 + refinement", "Krylov")]
        check(f"m = {m}, noise {noise:g}, seconds", [round(x, 0 if x >= 18 else 1 if x >= 0.95 else 2) for x in v], row)
    print(f"\n{count['ok']} ok, {count['FAIL']} failed")
    return count["FAIL"]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    raise SystemExit(main(p.parse_args().results) > 0)
