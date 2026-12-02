# Finding 0003: the large-frame benchmark, starting point (0.2, slice 1)

Date: 2026-12-02. The benchmark of `docs/PLAN.md` ("0.2: speed and large data"): the exit formula fitted with
`bam(discrete = TRUE, select = TRUE, nthreads = 1)` and section 3's knots on a synthetic frame of n rows that
`benchmarks/large_frame.py` and `benchmarks/large_frame.R` build bit for bit (integer hashes below 2^53, then only
+, -, *, /, sqrt and floor on doubles). `benchmarks/compare.py` checks the gates. Section 51 of
`oracle/make_fixtures.R` holds the frame and the fit at n = 4000 (`tests/test_benchmarks.py`).

Tier 1: one 4-vCPU session machine, mgcv 1.9.1 on R 4.3.3 (Debian, reference BLAS), hgam 0.1.0 with NumPy's
OpenBLAS, `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, run one after the other. Median of three fits after one
warm-up. Peak RSS is the whole process (`ru_maxrss`, `VmHWM`), so it includes the frame.

| n | mgcv time | hgam time | hgam / mgcv | mgcv peak RSS | hgam peak RSS |
|---|---|---|---|---|---|
| 4 000 | 1.14 s | 0.64 s | 0.56 | 244 MB | 140 MB |
| 100 000 | 6.80 s | 7.00 s | 1.03 | 294 MB | 494 MB |
| 1 000 000 | 69.9 s | 76.9 s | 1.10 | 911 MB | 3 435 MB |

(n = 4000 is one timed fit per side.) The time gate is missed at 10^5 and 10^6; memory is not gated below 3 x 10^7
rows, but hgam's grows at about 3.4 KB a row against mgcv's 0.9 KB, so 3 x 10^7 rows would need about 100 GB, far
past the 8 GB gate. mgcv's time on this machine is also linear in n (about 70 microseconds a row, on reference
BLAS); the tier-3 image may differ, and the milestone gate is measured there.

Every key result meets its gate at every n (frames identical, `frame_check` exact):

| n | eta, max abs | se, max rel | per-term edf, worst share of gate | structure |
|---|---|---|---|---|
| 4 000 | 7.0e-7 | 2.2e-6 | 2.6e-4 (ti) | exact (132 coefficients, 21 sp) |
| 100 000 | 5.0e-6 | 5.9e-7 | 3.8e-5 (`s(AttdAge):StudyYear_C`) | exact |
| 1 000 000 | 1.6e-7 | 5.4e-6 | 1.5e-3 (`s(FaceSize,PolYear)`) | exact |

At 10^6 mgcv warns `NaNs produced` from `sqrt(family$dev.resids(...))` once a fit; the fit converges and its key
results are the ones above.

## hgam's profile at 10^6 rows

`cProfile` over one fit after a warm-up (81.7 s under the profiler):

| Function | self time | share | calls |
|---|---|---|---|
| `bam_fitd._weighted_cross_products` (dense X'WX over all n rows) | 47.2 s | 58% | 38 |
| `ndarray.argsort` inside `np.unique` | 14.7 s | 18% | 436 |
| `bam_fitd` itself | 4.2 s | 5% | 1 |
| `_cr_basis_raw` | 2.8 s | 3.5% | 21 |
| everything else | 12.8 s | 16% | |

As in the plan's profile at 2 x 10^5: the dense n x p cross product is the bulk, and `np.unique`'s sort the next.
Slices 2 to 4 (`Xbd`, `XWXd`/`XWyd`, `diagXVXd`) remove the first and the n x p design that drives the memory;
slice 5 is for the second, if it is still above 20% after slice 4.
