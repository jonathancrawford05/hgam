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

## Slice 3c, step 2: the per-design choice of `xwxd` (2026-12-04)

Step 2 was to use `xwxd` / `xwyd` where the share of unique final-marginal index pairs is small and the chunked
products otherwise, with the threshold set by timing. `xwxd` now keeps each index-column pair's `np.unique`
structure between calls (the experiment branch's variant 2, `62ebc10`; `tests/test_discrete_xwxd.py` holds it to
section 53). One X'WX + X'Wz on the exit model's compact design, random weights, tier 1, one thread, median of three
after one call (10^7: one call after one), `benchmarks/xwx_paths.py` and the session's scratch script for 10^7. The
integer frame is the large frame with `AttdAge` and `PolYear` floored to whole years (95 and 21 values, not binned),
as real experience data hold them.

| frame | n | unique AttdAge x PolYear pairs / n | chunked (s) | `xwxd` + `xwyd` (s) | unique index rows / n | reduced (s) |
|---|---|---|---|---|---|---|
| synthetic | 10^5 | 0.950 | 0.136 | 0.365 | 0.999 | 0.162 |
| synthetic | 10^6 | 0.629 | 1.44 | 4.29 | 0.991 | 1.44 |
| synthetic | 10^7 | 0.100 | 15.1 | 46.3 | — | — |
| integer | 10^5 | 0.019 | 0.164 | 0.217 | 0.643 | 0.095 |
| integer | 10^6 | 0.002 | 1.47 | 3.99 | 0.132 | 0.234 |
| integer | 10^7 | 0.0002 | 15.2 | 46.0 | — | — |

Every route agrees with chunked to 1.2e-14 relative on X'WX and 2.9e-14 on X'Wz on the rows measured (the reduced route
was not run at 10^7). The pair-share column came from the session's scratch script; `xwx_paths.py` prints the
unique-index-row share only.

**There is no threshold.** `xwxd` is 2.7 to 3.1 times slower than chunked at 10^6 and 10^7 whether the share is 0.63
or 0.0002. Its cost does not follow the share: the exit model has about 210 sub-blocks (20 lead columns over the
term pairs), and each is a few NumPy passes over all n rows (the product of lead columns and weights, then a
`bincount`), at 17 ms a sub-block at 10^6 (`cProfile`: 3.6 of 4.1 s in `_xwx_ij` itself). mgcv's C fuses those
passes into one loop per term pair; NumPy cannot. Under option (d) as decided, the choice is therefore always the
chunked products, and the fit is unchanged.

**What does scale with the data's repetition** is the number of distinct rows of the index columns the design
refers to. X'WX and X'Wz depend on a data row only through that row of `k` and its weight, so summing `w` and `w z`
over rows that share it (one `bincount` each, on an inverse index found once per fit) and forming the products on
the distinct rows is exact up to summation order. It is hgam's own step, not mgcv's. On the integer frame at 10^6,
13% of rows are distinct and the products take 0.234 s against 1.47 s; on the synthetic frame nearly every row is
distinct and it costs nothing (1.44 s both). Finding the inverse took 0.2 s at 10^6, once. The same reduction
applies to `X beta` (`Xbd` on the distinct rows, then gathered). Not wired into the fit: it changes the mechanism
Jonathan chose on PR #89, so it is his question on this step's pull request.

## Slice 3c, step 2: a compiled `XWXd` kernel, measured (2026-12-04)

Jonathan asked, on the step 2 pull request, for option (c) to be measured so that it can be planned. The prototype is
`benchmarks/xwx_kernel.py`: the same branches, `rfac` / `alpha` cost rules and BLAS products as `_xwx_ij` (mgcv
`XWXijs`, discrete.c 1.9-4), but the O(n) work in Numba: one compiled loop over the rows per term pair accumulates
`Wbar` for all of the pair's sub-blocks at once, as mgcv's C does, instead of a few NumPy passes per sub-block.
With `--threads 4` the term-pair blocks run on a thread pool, as `XWXd0` runs them under OpenMP. Numba 0.68.1,
installed into the session's environment only; it is not an hgam dependency. One X'WX + X'Wz, tier 1, median of
three after one call (10^7: one after one); `OPENBLAS_NUM_THREADS` equal to the thread count. Times in seconds.

| frame | n | threads | chunked | `xwxd` NumPy | kernel | reduced (chunked) | reduced + kernel |
|---|---|---|---|---|---|---|---|
| synthetic | 10^5 | 1 | 0.159 | 0.413 | 0.130 | — | — |
| integer | 10^5 | 1 | 0.167 | 0.216 | 0.069 | — | 0.049 |
| synthetic | 10^6 | 1 | 1.62 | 4.38 | 1.25 to 1.39 | 1.67 | 1.02 |
| synthetic | 10^6 | 4 | 1.11 | — | 0.45 | — | 0.43 |
| integer | 10^6 | 1 | 1.55 to 1.75 | 4.17 | 0.69 to 0.82 | 0.236 | 0.126 |
| integer | 10^6 | 4 | 0.99 | — | 0.23 | — | 0.043 |
| synthetic | 10^7 | 1 | 16.9 | (46.3) | 13.4 | — | — |
| synthetic | 10^7 | 4 | 10.7 | — | 6.2 | — | — |
| integer | 10^7 | 1 | 16.2 | (46.0) | 6.7 | — | — |
| integer | 10^7 | 4 | 10.4 | — | 2.25 | — | — |

Ranges are two runs of the same case (scratch script, then the committed script); the machine is shared. The NumPy
`xwxd` at 10^7 is the earlier table's. Every kernel result agrees with chunked to 1.2e-14 relative on X'WX and 2.8e-14
on X'Wz; reduced + kernel to 5.7e-15 and 1.8e-14. The JIT compile costs about 2 s on the first call of a cold Numba
cache (`cache=True` keeps it on disk afterwards).

What this says:

- **The kernel removes `xwxd`'s NumPy penalty** (3.1 to 6.0 times faster than the NumPy `xwxd`) and beats chunked on
  every row: 1.2 to 1.3 times on one thread when nearly every row is distinct, 2.1 to 2.4 times on the integer frame.
- **It scales with threads; chunked does not.** Chunked gains 1.5 to 1.8x from 4 BLAS threads (its blocks are thin); the
  kernel gains 2.2 to 3.5x, so on 4 threads it is 1.7 to 2.5 times faster than chunked on the synthetic frame and 4.3 to
  4.6 times on the integer frame.
- **It combines with the row reduction.** On the integer frame at 10^6 the reduction alone is 0.236 s and the kernel
  on the reduced rows 0.126 s (0.043 s on 4 threads), 14 to 23 times faster than chunked. On the synthetic frame the
  reduction alone gains nothing but still helps the kernel (1.02 s against 1.25 to 1.39 s).
- Where the kernel's time goes at 10^6, one thread (`acc_*` are the accumulation loops): synthetic 1.26 s total,
  sparse accumulation 0.66 s over up to about 6e5 unique pairs (scattered writes), dense 0.23, diagonal 0.10, sparse product
  0.15, BLAS and Python 0.13; integer 0.61 s total, dense accumulation 0.50 s (memory-bound reads of `k`, the lead
  columns and `w`). Fusing more term pairs into one pass would cut the memory traffic further, but that goes beyond
  mgcv's own loop structure. Not tried.

## Slice 3c, step 3a: the distinct-row reduction in the fit (2026-12-04)

Jonathan's option (c) on PR #93, first part. `compact_design` finds the distinct rows of the index columns `ks`
refers to once per design (`distinct_rows`: one sort of packed int64 keys, rows kept in data order) and keeps them as
`CompactDesign.rows` when at most `DISTINCT_SHARE` = 0.9 of the data rows are distinct. `cross_products` then sums `w`
and `w z` over the data rows sharing one and forms the products on the distinct rows, and `xb` forms `X beta` there
and gathers it back. `r_factor` (the rank pivot, once per fit) stays on every data row. Products against every data
row and the dense design: 2.5e-16 (X'WX), 8.7e-16 (X'Wz), 3.0e-16 (X beta) relative.

One fit, tier 1, one thread, main and this step run alternately (`hgam.bam` as `benchmarks/large_frame.py`):

| frame | n | distinct rows / n | main (s) | this step (s) | main peak RSS (MB) | this step peak RSS (MB) | eta vs main, max abs |
|---|---|---|---|---|---|---|---|
| integer | 10^5 | 0.643 | 7.5, 7.0 | 5.8, 5.2 | 173 | 179 | 2.4e-10 |
| synthetic | 10^6 | 0.991 (not reduced) | 95.5, 101.0 | 102.2 | 720 | 719 | 0 |

**Why the share rule and data order.** The first version reduced every design and ordered the distinct rows by key.
CI then failed: on Python 3.14 the 4000-row large-frame fit (`tests/test_benchmarks.py`) stopped in `_fit_chol`
("X'WX + S_lambda is not positive definite"), and `test_outer_info`'s Hessian missed its asserted 1e-5 by 2.2e-5.
Neither failed locally (3.13). Where nearly every row is distinct the reduction only reorders the sum, so these were
rounding changes tipping fits that sit near their limits: the large frame at 4000 rows drives seven log smoothing
parameters to 11 to 14. With the share rule, every design above 0.9 distinct (both of those, and every fixture test)
runs exactly as on main. On the large frame at 4000 rows repeated three times, the fit with the reduction (data
order) and without differed by 5.7e-3 in eta and 0.34 in edf: that fit sits on a flat fREML ridge, where a
rounding-level change moves a key result past its gate (DEFERRED). The exit model on section 14's data repeated three
times moved by 9.2e-8 in eta and 6.2e-9 in edf, and that is the fit `tests/test_discrete_rows.py` holds.

The integer frame at 10^6 (13% distinct rows, where the products alone were 6.3 times faster) does not fit on main
or here: `bam_fitd` stops with a non-finite deviance (also at 2 x 10^4; DEFERRED).

## The whole-year frame: root cause and fix (2026-12-05, Jonathan's session)

`benchmarks/large_frame.py --whole-years` (AttdAge and PolYear floored to whole years, as real experience data hold
them) stopped `hgam.bam` with "bam_fitd: non-finite deviance" at 2 x 10^4 and 10^6 rows. mgcv 1.9.1 fits the same
frame (`Rscript benchmarks/large_frame.R N FILE REPEATS whole-years`) and converges at both.

**Cause.** hgam's links were not R's. Its cloglog inverse link was `1 - exp(-exp(eta))` with no bounds, so a P-IRLS
step that overshot to eta of about 3.6 or more gave `mu = 1` exactly in 13 rows at 2 x 10^4. Those rows have `y < 1`,
so the binomial deviance was infinite, and `bam_fitd` stops on a non-finite penalised deviance before step halving
can act (it halves only from iteration 3, as mgcv does). R's `make.link("cloglog")` keeps `mu` in `[eps, 1 - eps]`
(`-expm1(-exp(eta))`) and floors `mu.eta` at `eps`, so mgcv's deviance stays finite and its step control recovers.
The logit link (family.c's `logit_linkinv` / `logit_mu_eta`, clamped beyond |eta| = 30) and the log link
(`pmax(exp(eta), eps)`) had the same gap and are ported in the same change.

**After the fix,** tier 1, one thread, `benchmarks/compare.py`, measured on the pull request's final head (`71ffbdd`,
with the pivoted Cholesky below):

| frame | n | hgam (s) | mgcv (s) | hgam / mgcv | hgam peak RSS (MB) | mgcv peak RSS (MB) | eta, max abs | se, max rel | per-term edf, max abs |
|---|---|---|---|---|---|---|---|---|---|
| whole years | 2 x 10^4 | converges | converges | | | | 5.9e-7 | 2.1e-5 | 2.1e-4 |
| whole years | 10^6 | 30.0 | 49.2 | 0.61 | 759 | 919 | 9.5e-9 | 4.2e-10 | 2.3e-7 (share of gate) |

At 10^6 each time is the median of three timed fits after a warm-up (hgam 35.4, 30.0, 27.6 s; mgcv 46.7, 49.2,
49.2 s). Both sides ran at the same time on one 4-vCPU machine, one thread each. Before the pivoted Cholesky (the
links alone, `67f8745`) the 2 x 10^4 margins were eta 2.3e-8, se 2.7e-6 and edf 2.3e-5, and at 10^6 one timed fit
took 33.5 s against 45.4 s. The review of `71ffbdd` traced the step at 2 x 10^4 to rounding: no factorisation in that
fit drops a column (largest condition number 4.7e11), and pivoting reorders the arithmetic on a badly conditioned
Hessian. Every margin is far inside its gate. Every other fixture regenerates byte for byte, and all fixture margins
stay in their gates (`make test` 1132 passed on Python 3.13 and 3.14). Section 55 of `oracle/make_fixtures.R` holds
the links at the extremes, `g''/g'` as gam.fit3 forms it (`family_links_extremes`, within 4e-15 relative), the
whole-year fit at 2 x 10^4 (`bench_whole_years_20000`) and `Sl.fitChol`'s factor (`pivoted_chol_rank_deficient`).

**Second cause, found by CI on the same change.** On GitHub's runners (Python 3.14) the 4000-row synthetic fit then
stopped in `_fit_chol` with "X'WX + S_lambda is not positive definite", although it passed on Python 3.13 and 3.14
here. That fit drives seven log smoothing parameters to 11 to 14, so its penalised Hessian is close to singular and a
rounding change on another CPU tipped it. hgam used a plain Cholesky factor and stopped; mgcv's `Sl.fitChol`
(fast-REML.r) uses `chol(pivot = TRUE)` and drops the columns past `min(attr(R, "rank"), Rrank(R))`, so it fits.
`_fit_chol` now does the same (`_pivoted_chol`, LAPACK `dpstrf` with `tol = -1`, and `_r_rank`, mgcv's `Rrank` over
gdi.c's `R_cond`), held by section 55c.

## Slice 3c, step 3b: the compiled kernel in the fit (2026-12-05)

`hgam.engine._xwxd_numba` holds the loops of `benchmarks/xwx_kernel.py` (`acc_diag`, `acc_dense`, `acc_sparse`,
`sparse_mult`, `acc_xty`). With Numba installed (extra `fast`) `xwxd` / `xwyd` call them, and
`CompactDesign.cross_products` takes `xwxd` / `xwyd` with `drop` instead of the chunked products; without Numba
nothing changes. Against the NumPy loops: 1e-12 or better on section 53; the exit fit through the kernel against the
chunked fit: eta below 1e-8, same iteration count.

**First wiring was slower** (synthetic 10^6: 119 s against 83 s). Profile of one `cross_products` call at 10^6
(synthetic, one thread): 2.37 s against 1.30 s chunked, of which 0.8 s copying index columns to contiguous arrays
for every term pair and 0.5 s rebuilding lead columns in `xwxd` and again in `xwyd`. Both depend on the design
only, so they are now made once and kept in the `cache` dict (with a digest of the marginals, `ks`, `ts`, `dt`;
another design is refused). Then one call: synthetic 1.14 s against 1.13 s chunked; whole years 0.096 s against
0.186 s. Of the 1.14 s, 0.21 s is the two BLAKE2b checks of `k` (one in `xwxd`, one in `xwyd`).

One fit at 10^6, tier 1, one thread (`OPENBLAS_NUM_THREADS=1`, `benchmarks/large_frame.py`, median of three after
a warm-up; kernel and NumPy run one after the other on the same 4-vCPU machine):

| frame | kernel (s) | NumPy (s) | kernel peak RSS (MB) | NumPy peak RSS (MB) | eta, max abs | se, max rel | edf, max abs |
|---|---|---|---|---|---|---|---|
| whole years | 20.1 (19.1, 20.1, 21.6) | 25.1 (22.5, 25.1, 25.7) | 923 | 880 | 9.5e-9 | 1.9e-10 | 4.1e-9 |
| synthetic | 88.4 (87.4, 88.4, 89.8) | 85.8 (84.4, 85.8, 87.6) | 1085 | 853 | 3.3e-8 | 6.4e-7 | 1.3e-5 |

The kernel helps the whole-year frame (13% distinct rows, the shape real data have) by about a fifth and leaves the
synthetic frame (99% distinct, not reduced) where it was, 3% slower, with 232 MB more peak memory: the kept lead
matrices (n x sum of `rt`), contiguous index columns and each pair's row map are held for the whole fit, where the
NumPy loops rebuilt them per call. At 3 x 10^7 rows that would be about 7 GB more on that frame, against the 8 GB
gate; on the whole-year frame the cost is 43 MB at 10^6. Part of the difference may be transient: the loops
accumulate all `rt x ct` sub-blocks of a term pair at once, where mgcv's C makes one pass per sub-block (PR #96
review), so `acc_sparse` holds `npairs x rt x ct` doubles. The 232 MB was not split between the two. An earlier run of the same comparison (before the cache)
gave NumPy 83.1 s and 22.2 s, so differences of a few percent are within this machine's noise.

**After Jonathan's Q1 answer on PR #96 (option (d), and the cache stamped once).** The kernel now runs only where
the distinct-row reduction is on (`CompactDesign.rows` set); elsewhere `cross_products` keeps the chunked products and
no kernel state. `CompactDesign._k_rows` is a read-only copy that owns its data, and `xwxd` / `xwyd`'s cache trusts
that same object after hashing it once; any other `k` is hashed and checked as before. One call on the whole-year
frame at 10^6: 0.078 s (was 0.096 s with a BLAKE2b digest of `k` in each of `xwxd` and `xwyd`; chunked 0.186 s).

One fit at 10^6, one thread, the same machine. Whole years, runs alternated, NumPy then kernel, twice (median of
three each): NumPy 22.3 and 22.7 s, kernel 20.6 and 19.4 s, peak 831 / 821 MB against 884 / 885 MB; eta against
NumPy 9.5e-9. Synthetic (not reduced, so both runs take the chunked products): 83.6 s with Numba installed and 82.9 s
without, peak 797 and 804 MB, eta identical (difference 0).

## Slice 4: discrete predict and the measurement to 10^7 (2026-12-05)

Step 2 (PR #98) moved `GamFit.predict` on a discrete fit to `predict.bamd`'s path: newdata's compact design, eta by
`Xbd`, se by `diag(X Vp X')`. mgcv's discrete predict does not chunk rows (`block.size` reaches only
`predict.gam(type = "newdata")`), so no chunking was ported.

**Profile, synthetic frame, 10^6 rows, one thread (`benchmarks/predict_large.py --profile`).** One
`predict(se_fit=True)` over every row took 77 s, of which `diagxvxd` took 66 s: 265 `Xbd` passes over every row,
one per column of Vp (and its unit vector), in NumPy. `compress_covariates` took 8.8 s (11%, mostly `argsort`;
slice 5's 20% threshold is not reached) and `encode` 1.5 s. The synthetic frame is 99% distinct rows, so the
row reduction does not apply.

**`diag_xvx` by chunked dense rows.** Over every term `CompactDesign.diag_xvx` now forms `rowSums((X_b V) * X_b)` on
blocks of dense rows (`_blocks_t`, `CHUNK_BYTES`), hgam's substitution as `cross_products` is for `XWXd`;
`diagxvxd` stays for `lt` / `rt`. Exit formula fitted at 10^5, Vp, newdata at 10^6, one thread:

| frame | `diagxvxd` (s) | chunked (s) | max rel difference |
|---|---|---|---|
| synthetic (all rows) | 69.4 | 1.29 | 1.6e-11 |
| whole years (distinct rows) | 5.37 | 0.16 | 9.9e-12 |

**10^7, one fit then one predict over every row, one thread (`benchmarks/predict_large.py`), tier 1, 4 vCPU /
15 GB.** Peak RSS per phase from `VmHWM`, reset between phases. Both runs overlapped a `make test` on the same
machine for part of their time, so the times are upper bounds; the memory is not affected.

| frame | frame RSS (MB) | fit (s) | fit peak RSS (MB) | predict (s) | RSS before predict (MB) | predict peak RSS (MB) |
|---|---|---|---|---|---|---|
| whole years | 708 | 330 | 6020 | 92 | 948 | 2722 |
| synthetic | 707 | 1370 | 5906 | 176 | 947 | 2904 |

The fit's peak at 10^7 is about 6 GB on both frames. Scaled linearly to 3 x 10^7 that is about 18 GB, against
the 8 GB gate (`docs/PRIORITIES.md`), so the gate is at risk. 10^6 gave 0.8 GB, so the growth is about linear,
roughly 560 bytes a row beyond the frame. Predict adds about 1.8 to 2.0 GB over what is held before it at 10^7
(about 190 bytes a row): `encode`'s string handling of the two factors, the per-group sorts in `compress_covariates`
and `k` are the candidates. Neither has been split by allocation yet.

## The fit's memory at 10^7, first step: term states on `mf0` (2026-12-05)

**Split at 10^6 (whole years, one thread, tracemalloc snapshot at the traced peak).** On main the traced peak (566 MB)
came at the end of the fit, in `fit_term_state` (`bam_fit.py`), which rebuilt every cr and ti margin's unconstrained
design over all n data rows (n x 13 and n x 6 float64, 320 MB at 10^6) only to take `colMeans` over `mf0`'s rows for
`Z`: `sum_to_zero_null_space` reads nothing from that design but its width. `fit_term_state` now builds the cr basis on
`mf0`'s rows only inside a constraint frame (`gam()` is unchanged); `Z` is bit for bit main's
(`tests/test_discrete_constraint_rows.py`). The traced peak fell to 281 MB and moved into the P-IRLS loop.

| n | frame | frame RSS (MB) | fit peak RSS, main (MB) | fit peak RSS, this change (MB) | fit (s) |
|---|---|---|---|---|---|
| 10^6 | whole years | 223 | 767 | 455 | 27.2 / 23.5 |
| 10^6 | synthetic | 224 | 729 | 454 | 96.6 / 87.6 |
| 10^7 | whole years | 719 | 6020 (slice 4) | 3239 | 278 |
| 10^7 | synthetic | 720 | 5906 (slice 4) | 3239 | 1034 |

Fit times are this change's, one thread; at 10^6 main / this change, run back to back. At 10^7 the fit holds about 250
bytes a row beyond the frame (was about 530). Scaled linearly, 3 x 10^7 needs about 9.7 GB (frame 2.2 GB), still above
the 8 GB gate. What remains at the traced peak at 10^6, now inside the P-IRLS loop: `discrete_index`'s `k` (64 MB:
`np.column_stack` of int64 columns, then `.astype(np.intp)`, a second copy), `discretise_frame`'s binned copy of the
frame (24 MB), the factors' `encode` (16 MB), and n-length float64 working vectors in `bam_fitd` and the family
(8 MB each; `eta`, `mu`, `w`, `z`, their step-control copies `eta0`, `mu0`, and deviance temporaries).

## The fit's memory at 10^7, second step: the same values from fewer n-vectors (2026-12-06)

Every change gives main's values bit for bit: coefficients, fitted eta, edf, lambda, Vp and predict's eta and se
on both frames at 10^5 (`np.array_equal`), and every fixture test unchanged. `tests/test_fit_memory.py` holds each
piece to the form it replaces.

- `binned_frame`: `discretise_frame`'s binned covariates read as `mf0[name][k[, name]]` from `discrete_index`,
  without compressing a second time (`compress_covariates` shuffles unique rows and index together). On the compact
  path it is gathered after `bam_fitd`; before, only the prior weights' and offset's columns.
- `stack_index`: `k` in one `intp` allocation, not `column_stack` (int64) and then `astype(np.intp)`.
- `distinct_rows`: the packed key built in place from `k`'s columns, no copy of `k[:, cols]` (the synthetic
  frame's peak at 10^6 after the other changes).
- `bam_fitd`: `z`, `w`, `w z` and `sum(w z^2)` in place, freed after the cross products; `eta0`, `mu0` are
  references (they are rebound, never written, as R's `eta0 <- eta`).
- The binomial deviance, binomial variance and cloglog `linkinv` / `mu.eta` in place, in R's order.

Fit peak RSS (`VmHWM` reset after the frame), one thread, tier 1, 4 vCPU / 15 GB; main and this change at 10^6 run
back to back:

| n | frame | frame RSS (MB) | main (MB) | this change (MB) | fit (s) |
|---|---|---|---|---|---|
| 10^6 | whole years | 222 | 454 | 401 | 20.7 |
| 10^6 | synthetic | 222 | 453 | 392 | 88.2 |
| 10^7 | whole years | 718 | 3239 | 2822 | 216 |
| 10^7 | synthetic | 718 | 3239 | 2736 | 981 |

Beyond the frame the fit holds 210 (whole years) and 202 (synthetic) bytes a row at 10^7, against about 250.
Scaled linearly, 3 x 10^7 needs about 8.5 and 8.2 GB: still above the 8 GB gate. At 10^6 the traced peak is now
`k` (64 MB, 64 bytes a row: eight index columns as `intp`), the factors' int64 codes from `encode` (16 MB), the
distinct-row index (`first`, `inverse`, `k_rows`, 17 MB) and the P-IRLS vectors. `k` as int32 would save 32 bytes a
row (about 1 GB at 3 x 10^7), but `xbd`, `xwxd` and `diagxvxd` (`discrete_ops`) take `np.asarray(k, dtype=np.intp)`,
which would copy an int32 `k` on every call, so each consumer has to take `k` as it is first.

## The fit's memory at 10^7, third step: `k` as int32 (2026-12-06)

`stack_index` gives `k` as int32 when every value fits in 32 bits (R's `k` is an integer matrix), else `intp`
as before. `xbd`, `xwxd` / `xwyd` and `diagxvxd` (`discrete_ops._index_matrix`) take an int32 or `intp` `k` as it
comes instead of `np.asarray(k, dtype=np.intp)`, which would copy it on every call; `distinct_rows`, `CompactDesign`
(`_k_rows`, the block loops) and the Numba loops index with it unchanged. Index values are unchanged, so every
result is main's bit for bit: coefficients, fitted eta, per-term edf, lambda, Vp and predict's eta and se on both
frames at 10^5, with and without Numba (`np.array_equal`), and every fixture test.

Fit peak RSS (`VmHWM` reset after the frame), one thread, tier 1, 4 vCPU / 15 GB; main and this change run side by
side (four processes on four cores, so the times are not a benchmark):

| n | frame | frame RSS (MB) | main (MB) | this change (MB) | predict peak, main / this change (MB) |
|---|---|---|---|---|---|
| 10^6 | whole years | 222 | 414 | 372 | 399 / 363 |
| 10^6 | synthetic | 222 | 405 | 362 | 359 / 331 |
| 10^7 | whole years | 718 | 2824 | 2646 | 2282 / 2203 |
| 10^7 | synthetic | 719 | 2738 | 2647 | 2419 / 2202 |

Beyond the frame the fit holds about 193 bytes a row at 10^7 on both frames (210 / 202 before). Scaled linearly, 3 x
10^7 needs about 7.9 GB on both frames, just under the 8 GB gate.

Measured at 3 x 10^7, whole years, this change, one thread (the same script, alone on the machine): frame 1939 MB,
**fit peak 7720 MB** against the gate's 8192 MB (`benchmarks/compare.py`'s `MEMORY_GATE_MB`), fit 579 s; predict
232 s with a 6362 MB peak. This is `predict_large.py`'s fit peak at tier 1, not the gate's own measurement
(`large_frame.py`'s `peak_rss_mb` in the `bench` workflow at tier 3), and the synthetic frame was not run at 3 x
10^7 (at 10^7 its fit peak equals the whole-year frame's, 2647 against 2646 MB).

## The fit's memory at 3 x 10^7, fourth step: the gate's own number (2026-12-06)

The gate's number is `large_frame.py`'s `peak_rss_mb`: `ru_maxrss` over the whole process, frame included, with
the warm-up fit's result alive while the timed fit runs (`out = f()`). `large_frame.R` does the same
(`b <- bench_fit(d)` keeps the previous fit until the new one returns, and `peak_rss_mb` is `VmHWM`), so the two
scripts measure alike and the benchmark was not changed. `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python
benchmarks/large_frame.py --n 30000000 --whole-years --repeats 1`, tier 1, 4 vCPU / 15 GB, alone on the machine:

| | main (`ea8bc74`) | this change |
|---|---|---|
| `peak_rss_mb` | **8422** (over the 8192 MB gate) | **7278** |
| warm-up fit's whole-process peak (`VmHWM`, sampled) | 7720 | not sampled |
| `time_s` (one timed fit) | 514 | 507 |

On main the warm-up fit already peaked at 7720 MB; the timed fit added about 700 MB, the previous fit's `eta`, `y`
and prior weights (24 bytes a row). At the fit's peak (`distinct_rows`, sampled RSS with the main thread's stack at
10^6) tracemalloc listed five 8-byte-a-row arrays from `api._numeric`: `astype(np.float64)` copied every float64
column the model reads (AttdAge, PolYear, StudyYear_C, ExposCnt as weights and as the response's denominator) and
the response. `_numeric` now reads a float64 column through a read-only view; other dtypes are converted as before.
The fit copies only what it stores (`GamFit.y`, `prior_weights`, `offset`; `gam_model.owned`), so the fit is
independent of the caller's frame afterwards (`test_fit_owns_what_it_stores_and_leaves_the_frame_alone`), and the
read-only view means nothing in hgam can write into the caller's columns (the whole suite runs with it).

Same values: at 3 x 10^7 the JSON's `eta`, `se`, `sp`, `edf`, `rank` are equal to main's; at 10^5 on both frames the
coefficients, fitted eta, lambda, per-term edf, Vp and predict's eta and se are `np.array_equal` to main's.

`predict_large.py` at 10^6, one thread, main and this change side by side (fit peak / predict peak, MB): whole
years 370 / 362 to 332 / 324; synthetic 362 / 331 to 325 / 309. The synthetic frame was not run at 3 x 10^7.


## The 0.2 ladder on one machine (0.6 slice 1, 2026-12-31)

`bench` as one job (`benchmarks/pairs.py`), at `4562416`: three pairs in turn, one thread, default install, mgcv 1.9.4 in
the pinned image, 4 cores. `src/` is 0.5.1's. The processor differs between runs and is the same for both sides within
one, so compare the ratios across rows and not the seconds.

| frame | n | run | processor | hgam s, median | mgcv s, median | ratio, median (range) | gate | peak MB hgam / mgcv | eta max abs |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | 10^5 | 52976045516 | EPYC 7763 | 5.76 | 6.82 | 0.84 (0.83 to 0.85) | 2.5x | 171 / 277 | 1.5e-6 |
| synthetic | 10^6 | 52976373138 | EPYC 7763 | 62.9 | 76.4 | 0.83 (0.82 to 0.85) | 2.5x | 377 / 895 | 1.4e-7 |
| synthetic | 10^7 | 52976390845 | EPYC 7763 | 682.8 | 523.0 | 1.30 (1.29 to 1.31) | 2.5x | 2525 / 5260 | 2.0e-10 |
| synthetic, hgam alone | 3 x 10^7 | 52976407797 | not in the log | 1579.3 | | | 8192 MB | 7808 | |
| whole years | 10^7 | 52976424935 | EPYC 9V45 | 31.5 | 215.6 | 0.15 (0.14 to 0.15) | no slower | 2525 / 5754 | 3.8e-8 |

All gates met. The three ratios of a run now lie within 4% of each other. On the synthetic frame, where most rows are
distinct, hgam is faster up to 10^6 and 30% slower at 10^7.

## The fit's memory at 3 x 10^7, fifth step (0.6 slice 2, 2026-12-31)

The default fit peaked at 7807 MB on the synthetic frame at 3 x 10^7 (tier 3, `016fd24`), about 5% under the 8192 MB
gate; PLAN 0.6 asks for 7000 MB or less. Resident memory sampled with the main thread's stack (6 x 10^5 rows of the
synthetic frame with the reduction on, 1.5 x 10^6 of whole years) put the peak in three places close to each other:
the last covariate's sort in `discrete_index`, the P-IRLS loop, and the per-term edf after it. Each one is cut:

- `discrete_index` keeps its index columns as int32 while the later ones are found (`k`'s own dtype), and takes each
  parametric column, the response and the weights as float64 only while that column is compressed.
- Factor codes are int32, as R's are.
- `bam_fitd` no longer keeps the last iteration's `mu` to recompute the deviance it has just had; it drops the old `mu`
  before forming the new `eta`, `z` before the cross products, and the full-length `w` and `w z` once they are summed
  onto the distinct rows (`CompactDesign.row_sums`).
- `fit_engine_bam` drops the binned covariates before the per-term edf, and reads `mu` from the iteration.
- `_k_rows` no longer copies the gathered index a second time.

The traced peak of one fit grows by 143 bytes a row, against 191 on main (`tests/test_fit_memory.py`). Every number is
main's bit for bit at 60,000 rows on both frames, with the reduction on and off: coefficients, `eta`, smoothing
parameters, per-term edf, Vp, Vc, and predict's eta and se.

Measured with `benchmarks/large_frame.py --n 30000000 --repeats 1` (a warm-up fit, then one more), default install,
one thread:

| where | code | peak MB |
|---|---|---|
| tier 3 | 0.2.0 (`016fd24`) | 7807 |
| tier 1 (4 cores, 16 GB) | first cut (the last two items and two of the loop's vectors) | 7260 |
| tier 1 | this step | 6538 |
| tier 3 | 0.5.1 (52976407797) | 7808 |
| tier 3 | this step (52981863333, at `04f4ada`) | **6571** |

The peak comes early in the second fit; the first one peaks at 5848 MB (tier 1). At tier 3 the median time of three
fits was 1068 s, against 1579 s for 0.5.1. The logs do not show whether the two runs had the same processor, so that is
not a measurement of speed.

## Four threads (0.6 slice 4, 2026-12-31)

`bench` with `nthreads=4` on both sides, `[fast]` and every row through the kernel (`distinct_share=1.0`), BLAS on one
thread on both sides, on `835654d`, before slice 5. Medians of three pairs, each on one machine; every key-result gate
met. The gate is "no slower than mgcv" (docs/PRIORITIES.md).

| n | run | processor | hgam s | mgcv s | ratio (each pair) | peak MB hgam / mgcv |
|---|---|---|---|---|---|---|
| 10^6 | 53019484032 | Xeon 6975P-C | 26.5 | 34.0 | 0.78 (0.78, 0.78, 0.78) | 1012 / 843 |
| 10^7 | 53019486892 | EPYC 9V74 | 307 | 347 | 0.88 (0.92, 0.88, 0.88) | 4217 / 5788 |

mgcv's own deviance is `nan` in the 10^7 run, and in every one-thread run from 10^6 rows, on EPYC and Xeon machines. `bam`
sums the squares of the deviance residuals, so the likely cause, not traced, is the square root of a value that rounding
left just below zero. The deviance is reported, not gated.

## X beta in blocks of rows (0.6 slice 5, 2026-12-31)

PLAN 0.6 ports X beta's structure if it still takes above 10% of a one-thread fit at 10^7. Profiled after the threads
slice (synthetic frame, default path, tier 1, one thread, cProfile; another one-thread job ran beside it): 153 s of
849 s, 18%, nearly all in `tensor_xb`. X'WX and X'Wz took 616 s.

`tensor_xb` was already mgcv's `tensorXb` step for step. The excess was NumPy's: each of the products of a tensor term
made several arrays of n rows, and read the marginals by column from arrays stored by row. It now forms 8192 rows at a
time, from marginals stored by column. mgcv makes each pass over all n rows. Each row's sum has the same
terms in the same order, so eta is the same bit for bit. On 3 x 10^6 made-up rows, with other jobs running, a two-margin
term took 0.041 s against 0.121 s and a three-margin one 0.137 s against 0.476 s.

Whole fits at 10^6 on four threads, on a quiet machine: 39.2 s against 43.7 s before on the default install, and 24.6 s
against 28.6 and 29.6 s with `[fast]` and `kernel_all_rows=True`.

At 10^7, without the profiler and on a quiet machine, the default fit took 749 s on one thread and 449 s on four, with
the same bits.

`xbd` also has parts this does not touch. PR #147's review timed it alone on the benchmark fit's own call at 10^6 rows, one
thread: `tensor_xb` 0.075 s against 0.228 s, all of `xbd` 0.124 s against 0.274 s, so X beta went from 12.1% to 5.7% of a
profiled fit.

## The 0.6.0 ladder (0.6 slice 6, 2026-12-31)

`bench` on `10f6116`, whose `src/` differs from 0.6.0's only in `__version__`. Three pairs in turn on one machine per run,
BLAS on one thread on both sides, mgcv 1.9.4 in the pinned image, 4 cores. The processor differs between runs, so
compare ratios across rows and not seconds.

| frame, configuration | n | run | processor | hgam s, median | mgcv s, median | ratio, median (range) | gate | peak MB hgam / mgcv | eta max abs |
|---|---|---|---|---|---|---|---|---|---|
| synthetic, one thread, default | 10^5 | 53035749317 | EPYC 9V45 | 2.86 | 4.26 | 0.68 (0.67 to 0.69) | 2.5x | 170 / 287 | 1.3e-6 |
| synthetic, one thread, default | 10^6 | 53035686205 | Xeon 6975P-C | 46.8 | 63.2 | 0.75 (0.73 to 0.75) | 2.5x | 359 / 811 | 8.8e-8 |
| synthetic, one thread, default | 10^7 | 53035760197 | EPYC 7763 | 616 | 504 | 1.23 (1.22 to 1.24) | 2.5x | 2172 / 5260 | 2.0e-10 |
| synthetic, one thread, default, hgam alone | 3 x 10^7 | 53035770738 | EPYC 9V74 | 1000 | | | 8192 MB | 6571 | |
| whole years, one thread, default | 10^7 | 53035781091 | EPYC 7763 | 54.6 | 345.8 | 0.16 (0.16 to 0.16) | no slower | 2178 / 5302 | 2.1e-7 |
| synthetic, four threads, `[fast]` on every row | 10^6 | 53035688420 | Xeon 6975P-C | 24.6 | 33.0 | 0.73 (0.72 to 0.75) | no slower | 1000 / 843 | 7.6e-8 |
| synthetic, four threads, `[fast]` on every row | 10^7 | 53035791461 | Xeon 6975P-C | 236 | 352 | 0.66 (0.66 to 0.67) | no slower | 4208 / 5788 | 4.1e-11 |

All gates met.

## Own data: PLAN 0.2 item 3 (2026-12-10, Jonathan, PR #105 comment 7573571058)

Jonathan ran `benchmarks/compare_private.py` at `9ba0124` on ILEC 2012-19 (SOA), mapped to the exit formula's columns, on his own machine: MacBook Air, macOS arm64, 24 GB. Sides: hgam 0.2.0 without `[fast]`, against mgcv 1.9.4 on R 4.6.1. One thread on each side (`OPENBLAS_NUM_THREADS`, `OMP_NUM_THREADS` and `VECLIB_MAXIMUM_THREADS` all 1); medians of 3 fits after one warm-up. The row frames are nested samples of 40.07M mapped rows, and the aggregated frame sums the same rows to the formula's keys. No data left his machine.

| frame | n | eta, max abs | se, max rel | edf, worst share of gate | time hgam / mgcv (s) | ratio | peak MB hgam / mgcv* |
|---|---|---|---|---|---|---|---|
| aggregated | 57,104 | 6.5e-7 | 1.3e-7 | 1.2e-5 | 0.81 / 0.61 | 1.33 (miss) | 142 / 302 |
| rows | 99,711 | 9.6e-10 | 2.8e-9 | 3.7e-5 | 1.10 / 1.33 | 0.83 | 154 / 336 |
| rows | 999,312 | 2.4e-10 | 3.5e-10 | 1.3e-4 | 6.80 / 13.40 | 0.51 | 694 / 1,015 |
| rows | 9,999,939 | 6.7e-8 | 3.6e-8 | 9.0e-4 | 67.52 / 116.22 | 0.58 | 4,165 / 4,299 |
| rows | 30,001,355 | 2.2e-7 | 1.5e-7 | 1.4e-2 | 214.03 / 1,295.05 | 0.17 | 5,371 / 3,215 |

The structure is exact at every rung: 8 labels, 132 coefficients, 21 smoothing parameters, full rank, and both sides converged. "All gates met" from 10^5 to 3 x 10^7, including hgam's memory gate (5,371 MB against 8,192 MB at 3 x 10^7). *On macOS, mgcv's figure is its RSS at the end of the run, from `ps`: a lower bound on its peak, and not comparable with hgam's. The aggregated frame's time miss is below the ladder and is in `DEFERRED.md`.

## Tier-3 ladder misses: the measurement before a decision (2026-12-10, Jonathan's request on PR #105)

Jonathan dispatched `bench` on `main` (`c5c1fa0`, synthetic frame, one thread, hgam without `[fast]`, mgcv 1.9.4). Time ratio hgam / mgcv: 0.93 at 10^5, **1.10 at 10^6**, **2.53 at 10^7** (861.8 s against 341.2 s). At 3 x 10^7 mgcv was killed (exit 137), so that rung is hgam alone: 1438.8 s and 7803 MB, inside the memory gate. Key results passed at every compared rung. Measurement only below; no engine change.

**Distinct-row share of the synthetic frame** (the rows `compact_design` sees, tier 1). After binning there are 1000 x 1000 x 2 x 2 x 18 = 7.2e7 possible keys, so the share falls as n grows:

| n | distinct rows | share | reduction on (`DISTINCT_SHARE` 0.9) |
|---|---|---|---|
| 10^6 | 990,523 | 0.991 | no |
| 10^7 | 9,110,192 | 0.911 | no |
| 3 x 10^7 | 22,982,090 | 0.766 | yes |

On the whole-year frame the share is 0.132 at 10^6 and 0.014 at 10^7. So the tier-3 rungs at 10^6 and 10^7 ran hgam's full-row path. The reduction switches on at 3 x 10^7, which is why hgam's time grew only 1.67x from 10^7.

**One fit at 10^7, synthetic, tier 1** (4 vCPU / 15 GB, one thread, same frame on both sides; hgam under cProfile, mgcv 1.9.1 with reference BLAS under `Rprof`):

| part | hgam | mgcv 1.9.1 |
|---|---|---|
| whole fit | 1030 s (44 P-IRLS iterations, peak 2255 MB) | 895 s (44 iterations) |
| X'WX and X'Wz | 605 s: `cross_products`, 45 calls (dense rows 186 s, BLAS products about 420 s) | 726 s: `XWXd` 675 s, `XWyd` 51 s |
| X beta | 145 s (`xbd`; `tensor_xb` 120 s) | 56 s (`Xbd`) |
| covariate binning | 191 s (`compress_covariates`, `np.unique` sorts 183 s) | 11 s (`discrete.mf`, `compress.df`) |
| factor encoding | 34 s (`_strings` / `encode`) | (inside `model.frame`, 6 s) |
| other | about 55 s | about 57 s |

Reading:
- **X'WX costs about the same on both sides here.** At 13.4 s a call, hgam's chunked products match mgcv 1.9.1's `XWXd` at 15.3 s a call. `XWXd` avoids forming dense rows: it does O(n) work per pair of terms into small tables, where hgam does n·p² multiply-adds. On this machine that saves nothing.
- **mgcv is 2.6x faster on the tier-3 runner than here** (341 s against 895 s), while hgam takes about the same on both (862 s against 1030 s profiled). `XWXd` is the same algorithm in mgcv 1.9-1 and 1.9-4: the `discrete.c` diff changes only `int` to `ptrdiff_t`, for long vectors. So the runner's gain comes from its build or hardware (compiler flags, cache), and it falls on mgcv's scatter-heavy loops. That cannot be settled from here. It is why the tier-1 ratio (#103: 0.37 at 10^7 on whole years) and the tier-3 ratio differ.
- **Binning is hgam's clearest excess:** 191 s against mgcv's 11 s at 10^7. At 3 x 10^7 it took 662 s on this machine just to reach the design (half of tier 3's 1439 s fit). That is slice 5's work (PLAN: "only if above 20% of the time"); here it is 19% at 10^7, and more at 3 x 10^7.
- **X beta:** 145 s against 56 s, about 90 s of excess.

Without the binning and X beta excess (about 270 s), hgam's 10^7 fit would be about 760 s at tier 1. At tier 3 that would still not reach mgcv's 341 s unless X'WX also gets faster on the runner. The candidates to close that gap are the compiled kernel on all rows (`[fast]`, slice 6's threads, or both). Which one to take is Jonathan's decision.

## Slice 5: compression (2026-12-10, Jonathan's decision on PR #105)

The cause differed from what was expected. On the synthetic frame every `_unique_rows` call at 10^7 (18 of them) takes the **one-column** branch, because each ti margin is compressed alone. That branch called `np.unique(stacked, axis=0)` on an n x 1 array, which sorts a structured view: about 10 s a call at 10^7, against about 1 s for a 1-d sort. `compress_covariates` also called `_unique_rows` a third time on a binned term, where `compress.df` takes its index from the second `uniquecombs`.

The fix has three parts:
- The one-column branch is a 1-d `np.unique`.
- The several-column branch ranks each column's text once per distinct value and packs the ranks into a mixed-radix key, with an `axis=0` fallback (Jonathan's construction). It does not run on this frame.
- The index of the last call is kept.

`tests/test_unique_rows.py` holds the new function to the old one exactly on random frames: factor and numeric columns, 15-digit collisions, -0.0, more than two columns, and the overflow fallback. Every fixture test passes unchanged.

One fit, synthetic frame, tier 1, one thread, no warm-up. The host's speed drifted between runs: the 10^6 "before" fit took 134 s and then 120 s. So the 10^6 pair below was run back to back, and the compression time is the like-for-like number.

| n | fit before | fit after | compression before | compression after | fit without compression, before / after |
|---|---|---|---|---|---|
| 10^6 | 120.4 s | 105.7 s | 14.7 s | 1.0 s | 105.7 / 104.7 s |
| 10^7 | 1417.9 s | 1135.8 s | 249.9 s | 20.4 s | 1168.0 / 1115.4 s |

eta at the first rows and the summed edf are identical before and after, at both sizes. Peak RSS is unchanged (312 / 2254 MB).

**Projected tier-3 ratios.** Taking compression's share of tier-3 time to be what it is here (12 to 15% at 10^6, 18% at 10^7):
- 10^6: about 76 s becomes about 66 s against mgcv's 69 s, a ratio of about 0.95.
- 10^7: about 862 s becomes about 710 s against mgcv's 341 s, a ratio of about 2.1.

The re-dispatch measures it.

**The rest of the fit at 10^7** (about 1115 s here) is the full-row path. From the profile above (profiled scale, 1030 s run):
- X'WX and X'Wz: 605 s (dense rows 186 s, BLAS about 420 s; mgcv 1.9.1's `XWXd` + `XWyd` took 726 s here).
- X beta: 145 s (mgcv 56 s).
- Factor encoding: 34 s.
- Deviance, edf, pivot and other: about 55 s.

That is the next decision.

## Tier-3 re-dispatch after slice 5, with and without the kernel (2026-12-11, Jonathan's dispatches on `2c3114f`)

Synthetic frame, `bench` workflow, one thread, mgcv 1.9.4 in the pinned image; medians of 3 fits after a warm-up. "`fast`, `distinct_share` 1.0" is the `[fast]` extra with the row reduction forced on every row, so the compiled `XWXd` kernel runs on every row (finding 0004).

| n | hgam path | run | hgam s | mgcv s | ratio | peak MB hgam / mgcv | eta max abs | key results |
|---|---|---|---|---|---|---|---|---|
| 10^6 | default (kernel off, share 0.9) | 48692716642 | 63.06 | 73.46 | 0.86 | 402 / 898 | 1.4e-7 | all pass |
| 10^6 | `fast`, `distinct_share` 1.0 | 48689946697 | 61.28 | 71.62 | 0.86 | 828 / 883 | 5.9e-8 | all pass |
| 10^7 | default (kernel off, share 0.9) | 48694353349 | 658.87 | 497.75 | **1.32 miss** | 2524 / 5260 | 2.0e-10 | all pass |
| 10^7 | `fast`, `distinct_share` 1.0 | 48691217826 | 453.65 | 715.97 | 0.63 | 4301 / 5259 | 3.9e-11 | all pass |

- **Slice 5 on the default path:** 10^6 went from 1.10 to 0.86, and passes. 10^7 went from 2.53 to 1.32 (hgam 861.8 s to 658.9 s).
- **The kernel on one thread closes 10^7:** 0.63 (hgam 453.7 s). Within the hgam job, the kernel run is 1.45x faster than the default run on the same frame. At 10^6 the kernel changes little (61.3 s against 63.1 s).
- **mgcv's own time is noisy across runners:** at 10^7 it took 497.8 s on one runner and 716.0 s on another, for the same image and frame (it was 341.2 s on 2026-12-10). The ratio is within each dispatch, but the two 10^7 ratios come from different runners. Before a gate decision rests on 0.63, a repeat of each 10^7 case would show how much of the gap is runner variance.
- **The kernel's memory:** at 10^7 it held 4301 MB against 2524 MB on the default path, through the index-pair cache and `distinct_rows` on every row. At 3 x 10^7 that projects above the 8192 MB gate. Not measured.

## The final ladder at the release head (2026-12-11, Jonathan's dispatches on `016fd24`)

`bench`, default install, one thread, mgcv 1.9.4; gates of `docs/PRIORITIES.md` as revised on PR #105.

| frame | n | run | hgam s | mgcv s | ratio | gate | peak MB hgam / mgcv | eta max abs | result |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | 10^5 | 48710101799 | 5.62 | 5.16 | 1.09 | 2.5x | 173 / 284 | 1.6e-6 | all gates met |
| synthetic | 10^6 | 48710112095 | 34.26 | 72.86 | 0.47 | 2.5x | 402 / 894 | 1.3e-7 | all gates met |
| synthetic | 10^7 | 48710121893 | 835.27 | 673.71 | 1.24 | 2.5x | 2524 / 5275 | 2.0e-10 | all gates met |
| synthetic | 3 x 10^7 | 48710133086 | 1082.23 | killed (exit 137) after 1 h 27 m | n/a | hgam alone | 7807 / n/a | n/a | memory gate met (7807 <= 8192) |
| whole years | 10^7 | 48710143344 | 59.74 | 344.38 | 0.17 | no slower | 2529 / 6264 | 2.8e-8 | all gates met |

No synthetic rung is above 2.25x, so none is re-dispatched. Structure is exact at every compared rung: 8 labels,
132 coefficients, 21 smoothing parameters, full rank. At 3 x 10^7 the time and memory come from the hgam job's
log. Its `converged` flag is in the run's `bench-hgam` artifact, which this session cannot download (network
policy). mgcv's time at 10^6 and 10^7 differs from earlier runs again (72.9 s and 673.7 s here). That is the
runner variance finding 0005 describes.

**Own data re-run at the release head** (Jonathan, PR #105 comment 7620048062): ILEC 2012-19 mapped to the exit
formula's columns, his machine, one thread, mgcv 1.9.4, `016fd24`.

| frame | n | defaults: hgam / mgcv | `[fast]`: hgam / mgcv |
|---|---|---|---|
| rows | 10^5 | 0.58 | 0.47 |
| rows | 10^6 | 0.22 | 0.20 |
| rows | 10^7 | 0.17 | 0.16 |
| aggregated cells | 57,104 | 1.27 (below the ladder; DEFERRED) | |

Every key result passes at each size. Memory with `[fast]` at 10^7 was 4975 MB against 4585 MB on defaults
(+8.5%). The "about 70% more" figure is the synthetic frame's (4.3 GB against 2.5 GB at 10^7, with
`kernel_all_rows=True`). On whole-year data the reduction already runs, so `[fast]` adds little memory. The
3 x 10^7 synthetic rung's 7807 MB peak leaves about 5% headroom under the 8192 MB gate.
