# Noise-dependent precision for Tikhonov regularization

Code and results for the paper

> F. Awawdeh, *Noise-dependent precision for Tikhonov regularization: Mixed-precision preconditioning and iterative refinement*, 2026 (submitted).

The method solves (AᵀA + α²I)x = Aᵀb by iterative refinement. The preconditioner is stored in bfloat16 or fp16, its sums and its factorization are in fp32, and residuals are in fp64. The algorithm chooses α by the discrepancy principle, raises the storage precision only when needed, and stops with a certificate that rounding and iteration errors are below the noise level.

## Quick start

```bash
pip install -r requirements.txt
python adaptive_tikhonov.py          # small example, needs only numpy and scipy
```

```python
from adaptive_tikhonov import solve
x, info = solve(A, b, delta)         # scale A so that its norm is about 1; delta bounds the total data error
print(info["status"], info["format"], info["alpha2"])
```

`info["status"]` is `certified`, `target_not_reached`, `refinement_failed` or `alpha_limit`. Only `certified` carries the guarantee, and it is relative to `delta`. For separable blurs there is `solve_separable(A1, A2, B, delta)`.

In this file the half-precision formats are simulated: inputs and results are rounded and sums are in fp32. It shows accuracy and the choice of format, not speed.

## Check the paper

```bash
python check_paper.py                # compares the numbers in the paper with results/, a few seconds
```

## Reproduce the results

```bash
python src/build.py                  # compiles the kernels; GCC 12 or later, x86-64 Linux
python tests/test_quick.py           # about ten seconds
python experiments/03_bounds.py      # any experiment; writes to new_results/, never to results/
python check_paper.py --results new_results      # after running all experiments
python experiments/make_figures.py --results new_results
```

The walnut data must be downloaded first, see [data/README.md](data/README.md). Experiments 7 and 9 need them, and experiment 4 leaves out one matrix without them.

| Script | Paper | Tables in `results/` | Time* |
|---|---|---|---|
| `01_safe_range.py` | Figure 1(a)–(c), Section 7.2 | `safe_range`, `criterion_check` | 15 min |
| `02_full_solves.py` | Figure 1(d), Section 7.2 | `full_solves` | 5 min |
| `03_bounds.py` | Table 1, Section 7.3 | `bounds`, `stochastic_rounding`, `step_count` | 3 min |
| `04_underflow.py` | Section 7.1 | `underflow` | 2 min |
| `05_noise_and_format.py` | Table 2, Section 7.4 | `noise_and_format` | 5 min |
| `06_published_deblurring.py` | Table 3, Section 7.5 | `blur_width_fit`, `fixed_alpha_deblurring` | 15 s |
| `07_large_deblurring.py` | Table 4, Figure 3, Section 7.6 | `large_deblurring`, `large_deblurring_radius` | 35 min |
| `08_photon_tomography.py` | Section 7.7 | `photon_tomography` | 6 min |
| `09_walnut.py` | Figure 4, Section 7.8 | `walnut_error_level`, `walnut_runs`, `walnut_sweep` | 6 min |
| `10_timing.py` | Table 5, Section 7.9 | `timing` | not rerun |
| `make_figures.py` | Figures 1–4 | | 1 min |

*On two cores and 16 GB of memory. All scripts take `--out DIR` and `--max-n N` (skip larger problems).

## What was and was not rerun

- `results/` was produced by the scripts in this repository, except for `timing.csv`. It agrees with the runs made while the paper was written.
- `timing.csv` holds the original measurements on two cores of an Intel Xeon at 2.3 GHz with AMX. `10_timing.py` contains the same solvers in cleaned-up form. It was **not** rerun, because the machine used to prepare this repository has no AMX. It needs a CPU with AMX (bfloat16) and stops with a message otherwise. Its solver does not evaluate the rounding-error bounds of the stopping tests, as stated in the paper.
- The times on the walnut data and the separate times in Sections 7.6 and 7.9 that are quoted only in the text are not in `results/`.
- Random numbers come from fixed seeds. Another BLAS library can change the last digits, and near the limit of a format it could change a selected format.

## Kernels

`src/lowprec.c` forms Gram matrices and Cholesky factorizations in which every operation is rounded to fp16 or bfloat16. With AVX512-FP16 it uses the hardware instruction. Otherwise it computes the same correctly rounded result with AVX2 (round to odd in fp32, then one conversion to fp16). The two portable paths, AVX2 and 80-bit arithmetic, agreed bit for bit on five kinds of matrices, including cases with heavy underflow. `src/amx_gram.c` forms the bfloat16 Gram matrix with Intel AMX and is only used for the timings.

## Licence

The code is under the MIT licence, see [LICENSE](LICENSE). The Hubble image `data/HSTgray.jpg` comes from IR Tools and is under its own licence, `data/HSTgray_LICENSE.txt`.

## Use of AI

Claude (Anthropic) was used to write the code and to run the experiments; see the statement in the paper.
