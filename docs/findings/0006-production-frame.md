# 0006: The production-shaped frame, mgcv's fit at 10^5 and 10^6

Status: measurement (PLAN 0.3, slice 1, second step; 2026-12-11). Tier 1: mgcv 1.9.1, R 4.3.3, 4 vCPU / 15 GB,
`OPENBLAS_NUM_THREADS=1`, one warm-up fit then one timed fit.

## The frame and formula

`benchmarks/production_frame.py` and `production_frame.R` build the same frame from integer arithmetic (held code
for code up to row 9 x 10^6 by `make_fixtures.R` section 58a and `tests/test_production_frame.py`): issue `age`
20 to 75, `duration` 1 to 25, `AA = age + duration - 1`, `Dur = duration`, `log_Face_C` on 41 values in [-2, 2]
and `log_Face_Ct` its clip to [-1, 1.5], `Smoke` and the ordered `Smoke_o`, three `Pfd_*_Eff` slopes (16 values
each, wearing off to 0 by year 16), `prefWO` (0/1), `company_treaty` (1000 levels, nested in `company`, 100
levels), `exposure_adj` 0.5 to 10 with its log, and a death count from stochastic rounding of the expected
count. The formula is the reconstruction in `CONTINUATION.md`, with Jonathan's answers on PR #109: `by = Smoke_o`
on both `age` and `duration`, default `k` (custom knots are passed through `knots=` in both scripts). It is
fitted with `bam(family = quasipoisson, weights = exposure_adj, discrete = TRUE, select = TRUE, scale = 1.25)`.

## mgcv's fits

| n | time (s) | peak RSS (MB) | coefficients | rank | sp | converged |
|---|---|---|---|---|---|---|
| 10^5 | 38.7 | 838 | 1282 | 1282 | 19 | yes |
| 10^6 | 59.9 | 1787 | 1282 | 1282 | 19 | yes |

`scale.estimated` is FALSE at both sizes. Per-term edf at 10^6: the four parametric terms 1.0 each, `s(age)` 7.76,
`s(age):Smoke_oS` 5.54, `s(duration)` 7.42, `s(duration):Smoke_oS` 4.96, `s(log_Face_C)` 3.83, `ti(AA,Dur)` 12.3,
`ti(AA,log_Face_Ct)` 10.7, `s(company)` 91.4, `s(company):prefWO` 92.1, `s(company_treaty)` 750.7. The records are
`production_frame/mgcv_100000.json` and `mgcv_1000000.json`. The 10^5 fit (without times) is fixture
`production_frame_1e5`, which slice 9 holds hgam to.

Time grows far less than linearly from 10^5 to 10^6 (not profiled; with p = 1282 the p-cubed work per iteration
is a plausible floor). At 2.5 times mgcv, hgam's budget at 10^6 is about 150 s. (The first formula, without the duration difference
smooth, took 31.7 s and 59.0 s.)

## The two gaps measured (section 58c, 10^4 rows, 10 companies, 100 treaties)

- `cr` ignores `m`: `smoothCon(s(age, bs = "cr", m = 1))` and the default give the same X and S (difference 0), and
  a fit with `m = 1` on the `by = Smoke_o` smooth has the same linear predictor as without (difference 0).
- An ordered `by` gives one difference smooth, `s(age):Smoke_oS`, with its sum-to-zero constraint kept
  (9 coefficients at k = 10, as `s(age)` has).

## hgam today

`hgam.bam` refuses the formula. One term at a time (`tests/test_production_frame.py`): numeric slopes (gap 1),
`m=` (2), `by=` on `re` (3), `scale=` (4; `hgam.bam` has no such argument), `select=TRUE` with `s(age)` beside a
factor-by smooth (5), an ordered factor (6), an offset with prior weights (7). The two random effects alone at
10^5 are refused by the dense-design guard (0; 100000 x 1110, 0.83 GiB).

## Slice 2, first step: `re` in the compact design (2026-12-11)

With `re` ported to `compact_design`, the two random effects no longer fall back to the dense design, so gap 0's
refusal is gone. hgam builds the compact design to mgcv's own (section 59, `tests/test_discrete_re.py`), and the
fit takes the compact route. The cross products are still hgam's chunked dense rows, n p^2 per call. Model
`deaths ~ Smoke + s(age, bs="cr") + s(company, bs="re") + s(company_treaty, bs="re") + offset(log_exposure_adj)`,
quasipoisson, estimated scale, p = 1111, on this frame (100 companies, 1000 treaties), one thread:

| n | mgcv (s) | mgcv peak (MB) | hgam (s) | hgam peak (MB) | ratio |
|---|---|---|---|---|---|
| 10^5 | 22.9 | 719 | 72.2 | 313 | 3.2 |
| 10^6 | 20.0 | 1251 | 110.6 | 549 | 5.5 |

mgcv's time is one fit after a warm-up. hgam's is a single fit in a fresh process, so it includes first-call
costs. hgam's 10^6 rung runs on the distinct-row reduction (`DISTINCT_SHARE`); its 10^5 rung does not. Both
ratios are outside the 2.5x gate. The step that answers this is slice 2's second: indexed accumulation of the
`re` blocks, by `XWXd`'s diagonal path, not the dense rows.

## Slice 2, second step: indexed X'WX for `re` (2026-12-11)

`CompactDesign.cross_products` now gathers dense rows only for the blocks that are not `re` (p_d = 11 of 1111 on
this model) and accumulates every product with an `re` block by its index column: the `re` x `re` diagonal block as
`M' diag(bincount(k, w)) M` (`XWXijs`'s `i == j && si == 1` branch, discrete.c, mgcv 1.9-4), the two `re` blocks'
cross block through a SciPy COO of the weights over level pairs, and `re` x the other blocks as `M' S`, with
`S = sum_i w_i e_{k_i} x_i'` summed block by block. Same model as above, one thread, on the session's container
(not the GitHub runner; mgcv's times above are from the runner, so the ratios are indicative only):

| n | hgam before (s) | hgam after (s) | hgam after peak (MB) | mgcv, runner (s) |
|---|---|---|---|---|
| 10^5 | 70.4 | 13.5, 15.4 | 338 | 22.9 |
| 10^6 | 119.5 | 18.9, 19.2, 22.7 | 577 | 20.0 |

Single fits in a fresh process. eta against the chunked path's fit: 2.5e-14 at 10^5 and 4.5e-14 at 10^6. The
cross products fell from 58.5 s to 1.5 s of the 10^5 fit (22 calls); what is left is `Sl.fitChol`'s p x p
algebra (eigh, pivoted Cholesky, triangular solves, about 10 s), which does not grow with n.

## Slice 2, third step: `predict` on the compact design with `re` (2026-12-11)

`predict_compact_ported` accepts `re` without `by`; `predict_compact_design` builds its marginal as
`model.matrix(~ g - 1)` at newdata's levels and marks it `indexed`. On the model above, fit and predict at the
10^5-row training frame, one thread, session container: `predict(se_fit=True)` 2.8 s on the compact route against
157.1 s on the dense route it used before (n x p with p = 1111). Section 60 holds it to mgcv's `predict.bamd`.


## Slice 3, second step: a numeric `by` on `re`, fit and predict (2026-12-11)

`s(company, bs="re", by=prefWO)` is one block of two marginals (the by column, then the indicator, `dt` 2), so it
is not `indexed`; its rows are gathered with the other non-indexed blocks. Production frame, 100 companies, 1000
treaties, one thread (BLAS and OpenMP), session container, one fit each in one process (tier 1):

| n | two `re`: fit / predict(se) s | two `re` + `s(company, bs="re", by=prefWO)`: fit / predict(se) s |
|---|---|---|
| 10^5 | 12.6 / 3.1 (p = 1111) | 23.5 / 4.8 (p = 1211) |
| 10^6 | 19.3 / 6.8 | 27.6 / 13.9 |

The by term adds 8 to 11 s at both sizes. A profile of the 10^6 fit (32.3 s under cProfile): 18 calls of
`cross_products` 7.7 s in all (gathering every non-indexed block's rows included), `_fit_chol` 9.0 s,
`directions_through` (the rank pivot's search for unidentified directions) 7.1 s, factor encoding about 6 s. The
pivot search and `_fit_chol` do not grow with n, and the by block's rows are a minority of the products, so the by
is not folded into the indexed accumulation. mgcv was not timed on this formula; slice 9's ladder compares the
production formula against mgcv.

## Slice 9, fourth step: the ladder at 10^6 and 9 x 10^6 (2026-12-12)

`benchmarks/production_frame.py` and `production_frame.R` on the same frame (100 companies, 1000 treaties), one
warm-up fit and one timed fit each (`--repeats 1`), one thread (BLAS and OpenMP), run one after the other on the
session container (4 vCPU, 15 GB), tier 1: hgam 0.2.0 at `5e8e5d1`, mgcv 1.9.1 / R 4.3.3. Judged by
`benchmarks/compare.py` (the production frame's gates added in this slice).

| n | hgam time s | mgcv time s | ratio (gate 2.5) | hgam peak MB (gate 8192 at 9e6) | mgcv peak MB | eta max abs | se max rel | edf, share of gate |
|---|---|---|---|---|---|---|---|---|
| 10^6 | 133.4 | 64.2 | 2.08, pass | 817 | 1760 | 3.7e-12 | 2.9e-12 | 3.5e-4 |
| 9 x 10^6 | 1083.0 | 413.7 | **2.62, miss** | 5597, pass | 9562 | 1.0e-8 | 5.3e-8 | 2.6e-5 |

Structure is exact at both rungs (10 terms, 1282 coefficients, 19 sp, full rank). The key results and memory meet
their gates; the time at 9 x 10^6 does not. The ratio grows with n (2.08 to 2.62), so the excess is in the
n-dependent work, not the p x p algebra (which at p = 1282 is the same at both sizes). Not yet profiled. Each side
is one timed fit, so the ratio carries the run-to-run spread (mgcv's 10^7 time varied 498 to 716 s across tier-3
runners in finding 0003). The smooth-term rows are not in `compare.py` and were not compared at these rungs.

## Slice 9, fifth step: the indexed X'WX without a per-chunk sort or copy (2026-12-12)

A cProfile of one hgam fit at 10^6 (one thread, 161.5 s under the profiler) put 106.4 s in 25 calls of
`_indexed_cross_products`: 53.2 s its own (the dense X'WX of the 182 non-`re` columns, BLAS), 31.2 s in SciPy's
sparse products (17,425 of them, one per chunk and `re` block), of which 19.4 s was `ravel` copying the transposed
weighted rows into C order and about 5 s building each CSR from COO; then `_rows_t` 17.5 s, `_fit_chol` 16.3 s,
the rank pivot's `directions_through` 15.9 s, `xbd` 8.7 s, factor encoding 7.1 s. The other phases are p x p or
small, so the gap that grows with n is the cross products.

The change (`CompactDesign._indexed_cross_products`): each chunk's weighted rows are written once, rows by columns
in C order, and serve both X'WX and the scatter; the scatter is a CSC matrix whose row indices are the index
column itself (one entry per column, so no sort). X'WX and X'Wz equal the old ones bit for bit on the production
design at 10^6 (`np.array_equal`); one call 3.7 to 3.1 s. mgcv's own path, NumPy `xwxd` on the same design, took
4.7 s a call, so the chunked products stay.

The ladder again, same setup as the fourth step (one warm-up and one timed fit each, one thread, session container,
4 vCPU / 15 GB, tier 1, hgam at this slice's head, mgcv 1.9.1 / R 4.3.3), judged by `compare.py`:

| n | hgam time s | mgcv time s | ratio (gate 2.5) | hgam peak MB | mgcv peak MB | eta max abs | se max rel | edf, share of gate |
|---|---|---|---|---|---|---|---|---|
| 10^6 | 120.4 (was 133.4) | 76.9 (was 64.2) | 1.57, pass | 890 | 1760 | 3.7e-12 | 2.9e-12 | 3.5e-4 |
| 9 x 10^6 | 1022.3 (was 1083.0) | 494.7 (was 413.7) | 2.07, pass | 5570, pass | 9562 | 1.0e-8 | 5.3e-8 | 2.6e-5 |

"All gates met" at both rungs. hgam's own time fell 10% at 10^6 and 6% at 9 x 10^6; mgcv's rose 20% at both
between the two runs (different containers), which is most of the change in the ratio. Against the fourth step's
mgcv times the ratios would be 1.88 and 2.47, both under the gate but the second close to it. Each side is one
timed fit, so the ratio carries that spread (finding 0005); the 0.4 one-machine `bench` is the measurement that
removes it.


## Slice 9, sixth step: the `re` by block in the indexed accumulation (2026-12-12)

**Profile of 9 x 10^6, before the fifth step's scatter** (`production_frame.fit(frame(9000000))`, cProfile, one thread,
session container; 1460 s under the profiler, with the test suite running beside it for its first quarter, so read
the shares, not the seconds):
- `_indexed_cross_products`: 1099 s over 29 calls. Its own BLAS products took 578 s, the sparse scatter 306 s (the
  fifth step removed most of that) and the dense-row gather 178 s.
- `Xbd`: 115 s.
- The rank pivot's `directions_through`: 75 s.
- Factor encoding: 71 s (`api._strings`, a Python generator over 1.08 x 10^8 values).
- `r_factor`: 62 s.
- `distinct_rows`: 32 s, computed and then unused, since more than 0.9 of rows are distinct.
- `_fit_chol`: 19 s.

The gathered dense rows held p_d = 182 columns. 100 of them were `s(company, bs="re", by=prefWO)`, whose row is
`prefWO_i e_{company_i}`, an indicator scaled by one number.

**Change.** That block joins `CompactDesign.indexed`. The by value folds into the weights of the indexed
accumulation: `w s^2` on its diagonal, `w s_a s_b` against the other `re` blocks, `w s z` for X'Wz, and `s` as the
scatter's entries. The gathered rows drop to 82 columns, and the O(n p_d^2) product to about a fifth. The products
are the same up to summation order: against the chunked dense rows at 1e-12 of the largest entry
(`tests/test_re_numeric_by.py`), and against mgcv's `XWXd` at 1e-8 (section 61c, unchanged).

**Ladder** (one warm-up and one timed fit each, one thread, session container, tier 1, mgcv 1.9.1 / R 4.3.3; mgcv
run after hgam, not beside it). Measured before merging main, on a scatter equal to the fifth step's:

| n | hgam s, fifth step | hgam s, this step | mgcv s | ratio (gate 2.5) | hgam peak MB | eta max abs | se max rel | edf, share of gate |
|---|---|---|---|---|---|---|---|---|
| 10^6 | 120.4 | 85.4 | 59.85 (committed JSON) | 1.43, pass | 871 | 4.0e-12 | 2.6e-12 | 3.5e-4 |
| 9 x 10^6 | 1022.3 | 702.8 | 627.1 | 1.12, pass | 5556, pass | 1.0e-8 | 5.3e-8 | 2.6e-5 |

Rerun on the merged head (`6529d40`, the fifth step's scatter loop with the by values), same setup, hgam only,
judged by `compare.py` against the same mgcv records: 10^6 87.8 s, 866 MB; 9 x 10^6 620.6 s, 5548 MB; eta, se and
edf as in the table, "All gates met" at both.

mgcv's 9 x 10^6 time was 413.7 s in the fourth step's run, 494.7 s in the fifth's and 627.1 s here, so the ratio is
stated against the fastest: **9 x 10^6 1.50** (620.6 / 413.7; 1.25 against 494.7 s, 0.99 against 627.1 s) and 10^6
1.47 (87.8 / 59.85; 1.14 against the fifth step's 76.9 s). Both are under 2.5 and under the 2.25 re-dispatch line.
mgcv's record of the 627.1 s run is `production_frame/mgcv_9000000.json`.

## Slice 9, seventh step: the smooth-term rows at 10^6 and 9 x 10^6 (2026-12-12)

`production_frame.R` and `production_frame.py` now record `summary()`'s smooth-term rows (edf, Ref.df, Chi.sq,
p-value). The R side also records which smooths are random effects, and `chol_zeroes_trailing`, section 72c's
probe of whether this R's `chol(pivot = TRUE)` zeroes the rows `dpstrf` leaves unfactored.
`compare.summary_rows` gates them as `tests/test_production_fit.py` does at 10^5:
- Ref.df exact.
- Chi.sq 1% relative.
- The p-value gate, on every row, when mgcv's R zeroes those rows.
- From an R that keeps them (R 4.3.3, this session's), only Ref.df and the non-`re` Chi.sq are gated. The `re`
  rows (`reTest` on `b$R`) and the p-values are reported, not gated: mgcv's own `re` rows there follow `dpstrf`'s
  tie-breaking (section 72).

The ladder, both sides at this branch's head, one warm-up and one timed fit each, one thread, session container,
tier 1 (mgcv 1.9.1 / R 4.3.3, which keeps the rows). mgcv ran after hgam at each rung, never beside it.
`compare.py` reports "All gates met" at both rungs:

| n | hgam s | mgcv s | ratio | hgam peak MB | eta max abs | se max rel | Ref.df (non-`re`) | Chi.sq max rel (non-`re`) | `re` Chi.sq, reported |
|---|---|---|---|---|---|---|---|---|---|
| 10^6 | 84.7 | 74.5 | 1.14 | 869 | 4.0e-12 | 2.6e-12 | exact | 1.2e-11 | 0.78 |
| 9 x 10^6 | 641.1 | 746.3 | 0.86 | 5559 | 1.0e-8 | 5.3e-8 | exact | 8.8e-7 | 0.93 |

The `re` rows' Chi.sq differs by 78% and 93% relative against R 4.3.3's mgcv. This is the R-version effect section 72
records, not an hgam difference: from the pinned R 4.6.1 the same rows agree at 1.1e-3 at 10^5 (58b, tier 3).
Comparing them at full size needs mgcv run in the pinned image. `bench.yml` runs only the large frame, not the
production frame (see CONTINUATION). The records `production_frame/mgcv_1000000.json` and `mgcv_9000000.json` are
replaced by this run's, which carry the rows. mgcv's 9 x 10^6 time has now been 413.7, 494.7, 627.1 and 746.3 s
across four runs on this container class.

## Slice 9, eighth step: the production frame in `bench.yml` (2026-12-12)

`bench.yml` takes a `frame` input (`synthetic`, the default, or `production`). With `production` the mgcv job runs
`Rscript benchmarks/production_frame.R N mgcv.json` in the pinned image, the hgam job
`production_frame.py --n N --out hgam.json`, and the compare job `compare.py` as before, which gates the `re`
rows when the mgcv record's `chol_zeroes_trailing` is true (the pinned R 4.6.1). `whole_years` and `distinct_share`
are refused with the production frame (neither script takes them), and `n` must be a positive integer. The chain,
run locally at 10^5 with one repeat (tier 1, mgcv 1.9.1 on R 4.3.3): 29.9 / 43.6 s = 0.68, eta 5.2e-6, se 6.7e-6
relative, non-`re` Chi.sq 8.6e-5, "All gates met", exit 0. Jonathan dispatches the full-size rungs (10^6 and
9 x 10^6) once the pull request is merged; those runs decide the `re` rows at full size.

## The release ladder in the pinned image (2026-12-13, tier 3)

Jonathan dispatched `bench` with `frame: production` at `cc7f09e` (main after #130), runs 49042330516 (10^6) and
49042338454 (9 x 10^6): one thread, default install, mgcv 1.9.4 on R 4.6.1, median of three fits after a warm-up.
Both report "All gates met"; the `re` rows are gated (the pinned R zeroes `chol`'s trailing rows).

| n | hgam / mgcv time | ratio | peak MB hgam / mgcv | eta max abs | se max rel | per-term edf, worst share | Chi.sq max rel | p-value, share of gate |
|---|---|---|---|---|---|---|---|---|
| 10^6 | 52.13 / 29.39 s | 1.77 | 1114 / 1720 | 3.86e-12 | 1.30e-12 | 3.54e-4 | 1.20e-11 | 0 |
| 9 x 10^6 | 395.17 / 367.22 s | 1.08 | 5720 / 10030 | 9.99e-9 | 5.18e-8 | 2.60e-5 | 8.52e-7 | 2.10e-9 |

Ref.df equal on every row at both sizes; 1282 coefficients, 19 smoothing parameters, full rank on both sides.
This meets PLAN 0.3's definition of done, item 3, at tier 3.

## Jonathan's rc1 validation on production data (2026-12-17)

PLAN 0.3 item 4. Jonathan ran `hgam==0.3.0rc1` from PyPI against mgcv 1.9-4 on his production data in his work
environment and posted the margins (never the data). Measured by him; recorded here as he reported them.

- Setup: n = 8,934,511 rows, the full production formula as written. hgam was fitted on the exact frame mgcv
  fitted, exported from the mgcv model; the formula, knots, factor levels and fixed scale were read from the mgcv
  fit, and the two were compared row by row. The fit uses `re` with a numeric `by`, an ordered-factor `by`, bare
  numeric parametric slopes, `m = 1` on `cr`, quasipoisson with a fixed scale, and `select=True` with
  `allow_unverified_select=True` (below).
- eta: max |difference| **2.1e-8** on rows `round(seq(1, n, length = 1000))` (gate 1e-3 absolute). On all rows:
  max 4.3e-8, median 1.7e-9.
- Coefficients, matched by name: max |difference| 3.4e-8, including every level of the random effect terms.
- Per-term edf and log10(sp): equal to 4 decimal places on every smooth, the random effect terms included.
- Residual deviance: equal on both sides.
- Fit time: hgam 1,064 s, mgcv 708 s for the quasi fit, **1.50x** (gate 2.5x). Peak memory was not measured on
  this run; the tier-3 production frame at 9 x 10^6 rows peaked at 5720 MB (the release ladder above).

Every key result meets its gate. PLAN 0.3 item 4 is done; 0.3.0 is released from rc1's code (item 5).

**The earlier report is withdrawn.** A first report (2026-12-16, 8,953,783 rows) gave an eta difference of up to
6.6 in sparse levels of the random effect terms, recorded here for a day as a hypothesis about unidentified levels. Jonathan
traced it to his comparison setup: hgam had been fitted on a frame re-aggregated in Python, which put about 50k
cells in different face-amount bins. On identical input the difference is gone. It was neither a random-effect
nor a floating-point effect, and the `allow_unverified_select` path was not its cause.

**`select=True` at `k = 9` and `k = 11`.** Production uses those `k` on the smooths beside a factor-`by` smooth,
and ADR 0005's allowlist covers only section 70's `k = 10`, so the run passed `allow_unverified_select=True`. On
this fit edf and log10(sp) agree to 4 d.p.; that is one fit, not section 70's draws. Widening the allowlist is
0.3.1 (released as 0.4.0).

**Null deviance (not a key result).** With the residual deviance equal, the null deviances differ, so deviance
explained reads 27.6% against mgcv's 31.0%. mgcv 1.9-4's `bam` sets
`null.deviance <- sum(family$dev.resids(y, weighted.mean(y, w), w))` (`bam.r:2790`), ignoring the offset; its `gam`
refits the intercept with the offset (`glm(y ~ offset(offset))`). hgam's `null_deviance`
(`src/hgam/frontend/summary.py`) is the offset-aware null on both paths. Checked in the mgcv 1.9-4 source in this
session. Fixing it per path is 0.3.1 (released as 0.4.0). (Done 2026-12-21: `null_deviance` follows each path, the offset-aware null is
`null_deviance_with_offset`, held to `make_fixtures.R` section 73.)
