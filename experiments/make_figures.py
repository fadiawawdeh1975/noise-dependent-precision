"""Figures 1 to 4 from the saved tables: python experiments/make_figures.py [--results DIR] [--out DIR]

Figures 3 and 4 also need the image files (.npz, .npy) that experiments 7 and 9 write next to their tables.
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from common import ROOT, add_noise, blur_factor, hubble
from matplotlib.colors import LogNorm
from adaptive_tikhonov import solve_separable

BLUE, ORANGE, RED, PURPLE, GREY = "#0072B2", "#E69F00", "#D55E00", "#7B3294", "#4D4D4D"


def letter(ax, s, title):
    ax.set_title(rf"$\bf{{{s}}}$  {title}", loc="left", fontsize=10)


def difference(fig, ax, D, label):
    h = ax.imshow(np.maximum(abs(D), 1e-7), cmap="viridis", norm=LogNorm(1e-7, 1e-3))
    ax.axis("off")
    fig.colorbar(h, ax=ax, shrink=0.75).set_label(label)


def safe_range(res, out):
    C, F = pd.read_csv(res / "safe_range.csv"), pd.read_csv(res / "full_solves.csv")
    style = {"spectra": (BLUE, "o", "-"), "gravity": (RED, "s", "--"), "shaw": (PURPLE, "^", "-."), "tomography": (GREY, "D", ":")}
    fig, ax = plt.subplots(2, 2, figsize=(8.2, 6.9), layout="constrained")
    for a, s, (w, t) in zip(ax.flat, "abc", (("fp32", "Sums kept in fp32"), ("block", "Sums in fp16, blocks of 32"), ("sequential", "Sums in fp16, one running total"))):
        for p, (c, m, ls) in style.items():
            q = C[(C.format == "fp16") & (C.sums == w) & (C.problem == p)]
            a.plot(q.n, q.safe_u_over_alpha2, color=c, marker=m, ls=ls, ms=5, label=p.capitalize())
        a.set(xscale="log", yscale="log", ylim=(0.007, 90), xlabel="Unknowns n", ylabel="Largest safe u/α²")
        a.set_xticks([256, 512, 1024, 2048, 4096], ["256", "512", "1k", "2k", "4k"])
        a.minorticks_off()
        a.axhline(1, color="#999999", lw=0.8, zorder=0)
        letter(a, s, t)
    a, F = ax[1, 1], F[F.sums == "fp32"]
    edges = [0, 1, 3, 10, np.inf]
    for chol, c, hatch, lab, dx in (("fp32", BLUE, None, "Cholesky in fp32", -0.2), ("half", ORANGE, "//", "Cholesky in half precision", 0.2)):
        for i, (lo, hi) in enumerate(zip(edges, edges[1:])):
            ok = np.isfinite(F[(F.cholesky == chol) & (F.u_over_alpha2 >= lo) & (F.u_over_alpha2 < hi)].steps)
            a.bar(i + dx, max(100 * ok.mean(), 0.8), 0.36, color=c, hatch=hatch, edgecolor="#333333", lw=0.6, label=lab if i == 0 else None)
            a.text(i + dx, 100 * ok.mean() + 3, f"{ok.sum()}/{len(ok)}", ha="center", fontsize=8)
    a.set(ylim=(0, 150), xlabel="u/α² with α set from the noise", ylabel="Runs matching fp64 (%)")
    a.set_xticks(range(4), ["below 1", "1–3", "3–10", "above 10"])
    a.legend(frameon=False, loc="upper right")
    letter(a, "d", "Full solve, sums kept in fp32")
    fig.legend(*ax[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=4, frameon=False)
    fig.savefig(out / "fig1_safe_range.png", dpi=300)


def deblurring(res, out):
    X, A = hubble(), blur_factor(4)
    b, delta = add_noise(A @ X @ A.T, 0.01, [1000, 0])
    x, i = solve_separable(A, A, b, delta)
    y, _ = solve_separable(A, A, b, delta, ladder=("fp64",))
    fig, ax = plt.subplots(2, 2, figsize=(6.6, 6.4), layout="constrained")
    for a, s, im, t in zip(ax.flat, "abc", (X, b, x), ("True image", "Blurred, 1% noise", f"Algorithm 1 ({i['format']})")):
        a.imshow(im, cmap="gray", vmin=0, vmax=1)
        a.axis("off")
        letter(a, s, t)
    difference(fig, ax[1, 1], x - y, "Absolute difference")
    letter(ax[1, 1], "d", "Difference from fp64 result")
    fig.savefig(out / "fig2_deblurring.png", dpi=300)


def large(res, out):
    Z = np.load(res / "large_deblurring_images.npz")
    fig, ax = plt.subplots(1, 4, figsize=(10, 3), layout="constrained")
    for a, s, k, t in zip(ax, "abc", ("true", "data", "adaptive"), ("Walnut slice", "Blurred, 1% noise", "Algorithm 1 (bf16)")):
        a.imshow(Z[k], cmap="gray", vmin=0, vmax=np.quantile(Z["true"], 0.999))
        a.axis("off")
        letter(a, s, t)
    difference(fig, ax[3], Z["difference"], "Absolute difference")
    letter(ax[3], "d", "Distance to exact")
    fig.savefig(out / "fig3_large_deblurring.png", dpi=300)


def walnut(res, out):
    ref, x, y = (np.load(res / f"walnut_{k}.npy") for k in ("reference", "adaptive", "fp64"))
    S = pd.read_csv(res / "walnut_sweep.csv")
    fig, ax = plt.subplots(2, 2, figsize=(7.4, 7), layout="constrained")
    for a, s, im, t in zip(ax.flat, "ab", (ref, x), ("Reference (1200 projections)", "Algorithm 1 (bfloat16)")):
        a.imshow(im, cmap="gray", vmin=0 if s == "b" else None)
        a.axis("off")
        letter(a, s, t)
    difference(fig, ax[1, 0], (x - y) / abs(y).max(), "Relative to image maximum")
    letter(ax[1, 0], "c", "Difference from fp64 result")
    a, S = ax[1, 1], S[S.alpha2 > 0.9e-6]
    a.plot(S.alpha2, S.error, color="#222222")
    for f, h, c in (("bf16", 1.72, BLUE), ("fp16", 1.55, RED), ("fp32", 1.38, GREY)):
        a.plot([0.1, S.alpha2[np.isfinite(S[f])].min()], [h, h], color=c, lw=5, solid_capstyle="butt")
        a.text(0.085, h - 0.075, f + " converges", va="center", fontsize=8)
    a.set(xscale="log", xlim=(0.13, 7e-7), ylim=(0, 1.85), xlabel="α² (less regularization →)", ylabel="Relative error vs reference")
    letter(a, "d", "Error and usable formats")
    fig.savefig(out / "fig4_walnut.png", dpi=300)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, default=ROOT / "results")
    p.add_argument("--out", type=Path, default=ROOT / "figures")
    arg = p.parse_args()
    arg.out.mkdir(parents=True, exist_ok=True)
    for f in (safe_range, deblurring, large, walnut):
        try:
            f(arg.results, arg.out)
            print(f.__name__, "done")
        except FileNotFoundError as e:
            print(f.__name__, "skipped:", e)
