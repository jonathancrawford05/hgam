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
