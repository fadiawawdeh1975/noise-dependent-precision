"""Section 7.1, range of fp16: the analytical underflow term Psi / u and the entrywise bound (6)."""
import pandas as pd
from common import (FOUR, GEOMETRIES, DATA, blur_factor, depth, gamma, gram, line_integrals, np, out_dir, problem, projector, scale, sp, store,
                    walnut)
from scipy.sparse.linalg import LinearOperator, eigsh

u, us, xi = 2.0**-11, 2.0**-24, 2.0**-25


def top(A):
    op = LinearOperator((A.shape[1],) * 2, matvec=lambda v: A.T @ (A @ np.ravel(v)), dtype=float)
    return float(np.sqrt(eigsh(op, k=1, which="LA", tol=1e-10, return_eigenvectors=False)[0]))


def psi(name, A, half_sums):
    m, n = A.shape
    col = np.asarray((A.multiply(A) if sp.issparse(A) else A * A).sum(0)).ravel()
    s = 2.0 ** np.floor(0.5 * np.log2(2.0**13 / col.max()))
    entries = abs(A.data if sp.issparse(A) else A[A != 0])
    chi, c = xi * np.sqrt(m * n) / s, (1 + u) * top(abs(A))
    row = dict(matrix=name, m=m, n=n, rounded_to_zero=float((entries * s <= xi).mean()),
               fp32_sums=((1 + u) * (1 + gamma(m, us)) * (2 * c * chi + chi**2) + n * xi / s**2) / u)
    if half_sums:
        for w in ("block", "sequential"):
            row[w + "_sums"] = (1 + gamma(depth(m, w), u)) * (2 * c * chi + chi**2 + m * n * xi / s**2) / u
    return row


def entrywise():
    """|G~ - A^'A^| <= gamma |A^|'|A^| + (1 + gamma) m xi in scaled units, also for badly scaled matrices."""
    bad = total = 0
    for name in (*FOUR, "signed"):
        A, _ = problem(name, 256)
        A = A / np.linalg.norm(A, 2)
        for shrink in (1, 2.0**-7, 2.0**-10):
            s = scale(A) * shrink
            B = store(A * s, "fp16").astype(float)
            for w in ("block", "sequential"):
                g = gamma(depth(len(A), w), u)
                E = abs(gram(A, "fp16", w, s).astype(float) - B.T @ B)
                bad += int((E > g * (abs(B).T @ abs(B)) + (1 + g) * len(A) * xi).sum())
                total += E.size
    return bad, total


if __name__ == "__main__":
    arg = out_dir(__doc__)
    rows = []
    sizes = {"spectra": (256, 512, 1024, 2025), "tomography": (256, 529, 1024, 2025, 4096), "signed": (256, 1024, 2025)}
    for name in (*FOUR, "signed"):
        for n in sizes.get(name, (256, 512, 1024, 2025, 2048, 4096)):
            if n <= arg.max_n:
                rows.append(psi(name, problem(name, n)[0], True))
    for y, half in ((4, None), (6, None), (8.5, 15)):
        rows.append(psi(f"blur y={y}", blur_factor(y, half_width=half), False))
    s = np.linspace(-1, 1, 95)
    for geo, th in GEOMETRIES.items():
        P, exact = projector(64, th, s), line_integrals(th, s).ravel()
        for I0 in (1e3, 1e4, 1e5, 1e6, 1e7):
            counts = np.maximum(np.random.default_rng([int(I0), len(th)]).poisson(I0 * np.exp(-3 / exact.max() * exact)), 1)
            Aw = (sp.diags(np.sqrt(counts)) @ P).tocsr()
            rows.append(psi(f"photon {geo} {I0:.0e}", (Aw / top(Aw)).tocsr(), False))
    if (DATA / "Data82.mat").exists():
        rows.append(psi("walnut", walnut()[0], False))
    T = pd.DataFrame(rows)
    T.to_csv(arg.out / "underflow.csv", index=False)
    sg = T.matrix == "signed"
    print("fp32 sums, Psi/u: nonnegative", T[~sg].fp32_sums.max(), "signed", T[sg].fp32_sums.max())
    print("fp16 sums, Psi/u: blocks", T.block_sums.max(), "| sequential, n <= 1024", T[T.n <= 1024].sequential_sums.max())
    print("entrywise bound: %d violations in %d entries" % entrywise())
