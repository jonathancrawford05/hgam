# Finding 0003: the large-frame benchmark, starting point (0.2, slice 1)

Date: 2026-12-02. These are the starting measurements of `docs/PLAN.md` "0.2: speed and large data", made with the
benchmark scripts in `benchmarks/`. They were taken on this session's machine (4 vCPU, 15 GB), at tier 1: mgcv
1.9.1 on R 4.3.3 with Debian's reference BLAS, and hgam 0.1.0 with NumPy 2.5.4, SciPy 1.18.1 and their OpenBLAS.
Both sides ran with `OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1`, and each figure is the median of three fits
after one warm-up. The JSON each side wrote is in `large_frame/`. Tier 3 (the `bench` workflow in the pinned image,
on `ubuntu-latest`) is slice 7.

## The frame

`benchmarks/large_frame.py` and `large_frame.R` build the exit model's columns from hashes of the row index: a
quadratic in i mod 2^31 - 1, then a MINSTD multiplier. Every intermediate is an integer below 2^53, so R's doubles
and NumPy's int64 give the same values. `tests/test_benchmarks.py` checks this exactly against section 51 at the
first 2000 rows and at the last 2000 rows of 3e7.

The columns:

| Column | Values |
|---|---|
| `AttdAge` | 3761 values on a 1/40 grid over [1, 95] |
| `PolYear` | 2001 values on a 1/100 grid over [1, 21] |
| `StudyYear_C` | -8.5 to 8.5 in steps of 1 |
| `FaceSize` | two levels |
| `Smoke` | two levels, a fifth of rows `S` |
| `ExposCnt` | 200 to 5000 |
| `DthCnt` | an integer rate, rounded stochastically |

`DthCnt`'s rate is Gompertz-like in age. A smoker effect falls with age, a face-size effect changes with policy
year, and there is a select ramp, a trend in study year and 10% multiplicative noise.

`AttdAge` and `PolYear` have more than 1000 unique values, so `discrete.mf` bins them. Both fits are full rank
(132 of 132) at every n measured.

## Starting table

| n | mgcv time (s) | hgam time (s) | hgam / mgcv | mgcv peak RSS (MB) | hgam peak RSS (MB) | eta, max abs | se, max rel | edf, worst share of gate |
|---|---|---|---|---|---|---|---|---|
| 4 000 | 1.11 | 0.65 | 0.59 | 245 | 140 | 5.6e-7 | 4.3e-6 | 5.4e-4 |
| 100 000 | 6.22 | 7.71 | 1.24 | 289 | 499 | 1.6e-6 | 2.3e-5 | 2.5e-3 |
| 1 000 000 | 86.0 | 89.6 | 1.04 | 865 | 3433 | 9.7e-8 | 2.6e-6 | 1.1e-3 |

The n = 4000 row is one timed fit per side. The other two rows are the medians of three.

**Key results.** Every one meets its gate at every n, as `benchmarks/compare.py` reports. Structure is exact: 8
smooth labels, 132 coefficients, 21 smoothing parameters, full rank on both sides.

**Run time.** The time gate is missed at 10^5 and 10^6. hgam is 1.24 and 1.04 times mgcv's time, which is
close to parity. mgcv's own time grows faster than linearly here: 6.2 s to 86 s for ten times the rows.

**Memory.** hgam's peak memory grows at about 3.3 KB a row, against mgcv's 0.6 KB. Extrapolated to 3e7 rows, that
is about 100 GB for hgam against the 8 GB gate. The cause is structural, as the plan states.

The timed fits ran at different times, one after another, on a shared machine. At 10^6 rows two runs of mgcv's
median were 93.8 s and 86.0 s, so a single comparison near 1.0 is inside that noise.

## Where hgam's time goes

This is `cProfile` of one fit at 2 x 10^5 rows, which took 15.0 s under the profiler:

| Share | What | Where |
|---|---|---|
| 55% (8.2 s, 31 calls) | dense X'WX over all n rows | `bam_fitd._weighted_cross_products` |
| 19% (2.9 s) | `np.unique`'s argsort | `compress_covariates` (inside `discrete_model_frame`, 2.2 s cumulative, and `discretise_frame`, 0.7 s) |
| 7% (1.1 s) | the n x p design | `assemble_model_design` |
| 4% (0.6 s) | string factor encoding, a Python loop over rows | `api._strings` |

This matches Jonathan's profile in the plan (54% and 23%). Slices 2 to 4 (`Xbd`, `XWXd`/`XWyd`, `diagXVXd`) remove
the n x p design and the X'WX over n rows. Slice 5 (compression) is due only if the sort is still above 20% after
slice 4. The factor encoding is not in the plan; it is about 4%, so it waits under the stop rules.

## Slice 3c attempt: `bam_fitd` on the compact design (2026-12-02, not merged)

`bam_fitd` was switched to `xwxd` / `xwyd` / `xbd` on `compact_design` (dense path kept for terms `compact_design`
refuses; rank-pivoted columns as `drop`). Every test passed: 1094, with every fixture margin inside its gate. 14 of
415 margins rose at rounding level (largest: exit eta 7.5e-8 to 9.2e-8 abs, gate 1e-3), 34 fell. eta against the
dense path: 2.2e-9 relative at 4000 rows, 5.2e-8 absolute at 10^6. But one fit took longer, tier 1, one thread:

| n | dense (s) | compact, SciPy COO per sub-block (s) | compact, cached pair structure (s) | cached + BLAS on gathered rows (s) |
|---|---|---|---|---|
| 100 000 | 8.4 to 9.8 | 25.5 | 15.2 | 21.9 |
| 1 000 000 | 90.9 | — | 258.5 | — |

The reason: the two 1000-row final marginals (AttdAge, PolYear) give 0.95 n unique index pairs at 10^5 and 0.63 n
at 10^6, so `Wbar` is barely smaller than the data, and NumPy forms each of the roughly 80 term pairs' sub-blocks as
separate passes over n-length arrays, where mgcv's C fuses them in one loop. At most 10^6 pairs exist, so at 3 x 10^7
rows the share is at most 0.033 and the compact products should win; at 10^5 and 10^6 they lose. Not merged: it
would move the time gate the wrong way. Jonathan decided on PR #89 (option (d)): chunked dense X'WX by default,
compact `xwxd` / `xwyd` where the share of unique pairs is small, the threshold set by measurement.

The three variants, rebuilt on 2026-12-03 with the scripts and margin reports behind this table, are on the
branch `experiment/0.2-3c-compact-bam-fitd` (one commit each: `53cbea2`, `62ebc10`, `6a8ed73`; README in
`benchmarks/experiment_3c/`). Not for merging.

## Slice 3c, step 1a: chunked dense X'WX from the compact design (2026-12-03)

`bam_fitd(..., compact=)` forms X'WX and X'Wz by `CompactDesign.cross_products`: the dense rows of one block of
data rows are gathered from the compact design (transposed, so each gather is `np.take` along a small marginal's
rows, and an unconstrained tensor's last Kronecker factor is written in place) and accumulated with BLAS. The
block is 4 MB (`CHUNK_BYTES`, about 4 000 rows at p = 132), so the gather and the product stay in cache. Single
X'WX + X'Wz, tier 1, one thread:

| n | dense `_weighted_cross_products` (s) | chunked, 2 048 rows (s) | 4 096 rows (s) | 8 192 rows (s) | 65 536 or 250 000 rows (s) |
|---|---|---|---|---|---|
| 100 000 | 0.121 | 0.122 | 0.120 | 0.130 | 0.19 |
| 1 000 000 | 1.28 | 1.36 | 1.25 | 1.27 | — |

`X beta` stays the dense `x @ beta` in this step: `xbd` on the same design took 0.32 s per call against 0.13 s at
10^6 (17 ms against 6 ms at 10^5), one call per P-IRLS iteration, which made a whole fit 10% slower at 10^6
(88.8 s against 80.9 s) when it was used. A vectorised `tensor_xb` (einsum over row blocks) was no faster. Step 1b
removes `x`, so `X beta` must come from the compact design there; that cost is 1b's to solve or record.

One fit, `benchmarks/large_frame.py`, tier 1, one thread, median of the timed fits (main = the dense path):

| n | main (s) | this step (s) | main peak RSS (MB) | this step peak RSS (MB) |
|---|---|---|---|---|
| 100 000 | 6.83 to 7.75 (6 runs) | 7.48, 8.17 (2 runs) | 482 | 492 to 503 |
| 1 000 000 | 80.9, 93.3 | 92.1 | 3418, 3421 | 3470 |

Run-to-run spread on this machine is about 10%; the two paths are inside it. Peak memory is unchanged in
substance (the n x p design is still built, step 1b). eta against the dense path at 10^6: 2.6e-9 absolute, se
1.4e-8 relative, edf 2.9e-7 absolute.

## Slice 3c, step 1b, first part: rank pivot and per-term edf without `x` (2026-12-04)

`fit_engine_bam` takes the rank pivot and the rank-deficiency warning through `CompactDesign.r_factor` (TSQR of
`X N` over the same 4 MB row blocks, `pivot_kept` in `gam_rank_pivot.py`) and the per-term edf's `X'WX` through
`CompactDesign.cross_products` at the final working weights. The rank is taken from the singular values of the
triangle, as before (not from `N' X'X N`, which squares the condition number and would put a deficient direction
at the eps floor). `bam_fitd`'s own `xwx` is not reused for the edf: it is at the last iteration's weights, before
the final coefficient update. `design["x"]` is still built and still used for `X beta`.

One fit, `benchmarks/large_frame.py`, tier 1, one thread, timed fits (median first):

| n | main (s) | this step (s) | main peak RSS (MB) | this step peak RSS (MB) |
|---|---|---|---|---|
| 100 000 | 7.68 (7.26, 7.79) | 7.30 (6.96, 7.86) | 509 | 494 |
| 1 000 000 | 91.2 (90.1, 99.2) | 86.3 (85.8, 87.8) | 3491 | 3392 |

Inside this machine's 10% run-to-run spread. Against main, eta and se at the 1000 benchmark rows are identical (the
rank decision and the fit did not move) and per-term edf moved by 8.4e-10 at 10^6 (2.3e-12 at 10^5). Peak memory
falls by about 0.1 GB only: the n x p design is still built, and the peak is not in the edf's weighted copy.

## Slice 3c, step 1b, rest: no n x p design in the discrete fit (2026-12-04)

Where the compact design is ported, `fit_engine_bam` builds the penalties and the term layout on `mf0`'s rows, as
`gam.setup(..., data = mf0)` does (bam.r), and never forms the n-row design: `X beta` is `Xbd` on the compact
design (`CompactDesign.xb`), and the cross products, rank pivot and per-term edf read it as in steps 1a and 1b. The
fit's `design` carries no `"x"`. Building the penalties on `mf0` is mgcv's path: the ti term's `scale.penalty` step
depends on the rows it is evaluated at, and on the data rows it missed mgcv's `S` by 6.0e-2; on `mf0` it is 2.1e-10
(section 54). The exit fit's smoothing parameters against mgcv: 5.6e-2 relative on main, 6.8e-3 here (not gated).

One fit, `benchmarks/large_frame.py`, tier 1, one thread, timed fits (main and this step run alternately):

| n | main (s) | this step (s) | main peak RSS (MB) | this step peak RSS (MB) |
|---|---|---|---|---|
| 100 000 | 8.04, 8.64, 10.9; 8.57, 8.96, 10.41 | 7.95, 8.91, 9.76; 8.26, 9.01, 7.21 | 495, 497 | 192, 194 |
| 1 000 000 | 103.9, 95.1 | 90.8, 88.2 | 3401 | 761 |

Peak memory falls by 61% at 10^5 and 78% at 10^6. Time is main's within this machine's spread: `Xbd` costs about
7 ms more per call than the dense gemv at 10^5 (15 ms against 8 ms, 35 calls a fit), and not assembling the n-row
design saves about as much. Against main, at the 1000 benchmark rows: eta 1.5e-8 (10^5) and 1.2e-7 (10^6)
absolute, se 3.3e-7 and 2.9e-6 relative, edf 3.1e-6 and 6.1e-5, sp 1.5e-2 relative (the ti penalty's scale).
