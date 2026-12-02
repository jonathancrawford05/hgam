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
