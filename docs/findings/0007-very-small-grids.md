# 0007: Which very small grids give an unreliable REML fit without a warning

Measured 2027-01-01 on hgam 0.6.1 and mgcv 1.9-1 (tier 1). Jonathan asked for a warning when a fit on a very small,
sparse grid isn't reliable. The rule had to come from a measurement, not from a row count picked in advance. All data is
made up, so the true curve is known. The designs, their seeds and the scripts behind every count are in
`docs/findings/very_small_grids/`; `tables.py` prints the numbers. Counts that involve mgcv can shift by a few
from one machine to another, because a fit it hangs on is stopped after 30 s.

## The gap

| Designs | Fits | Rows |
|---|---|---|
| Grids like Polaris-re's: age by year, `s + s + ti` and two random effects, 60 to 116 coefficients, 5 to 30% of cells kept | 648 | 7 to 200 |
| General: one or two `cr` smooths, `+ ti`, `te`, factor `by`, `re`; five families | 900 | 8 to 60 |

Of the 1388 fits that hgam gave without a warning, 15 used up almost all their rows: fewer than 1.25 residual degrees of
freedom (`n - edf_total`) were left, in a family whose scale is estimated. All have at least as many coefficients as rows
(8 to 34 rows). Most pass through every value. Their scale and standard errors are close to zero and say nothing about how
well the curve is known. mgcv gives the same kind of fit. It was silent on 11 of the 15, and on the other 4 warned
"gam.fit3 algorithm did not converge".

## Where the line goes

Share of rows whose true value lies within two standard errors of the fit, on 5338 new designs of 6 to 14 rows
(gaussian, `Gamma(link="log")`, quasipoisson), for the fits without a warning:

| Residual degrees of freedom | Fits | Rows within 2 se of the truth | Fits with under half their rows there |
|---|---|---|---|
| below 0.01 | 361 | 0.01 | 1.00 |
| 0.01 to 0.25 | 18 | 0.11 | 0.89 |
| 0.25 to 0.50 | 28 | 0.51 | 0.46 |
| 0.50 to 0.75 | 27 | 0.42 | 0.56 |
| 0.75 to 1.00 | 39 | 0.47 | 0.51 |
| 1.00 to 1.25 | 98 | 0.45 | 0.57 |
| 1.25 to 1.50 | 49 | 0.68 | 0.27 |
| 1.50 to 1.75 | 56 | 0.71 | 0.23 |
| 1.75 to 2.00 | 100 | 0.73 | 0.22 |
| 2.00 to 2.50 | 183 | 0.69 | 0.26 |
| 2.50 to 3.00 | 249 | 0.81 | 0.08 |
| 3.00 to 4.00 | 518 | 0.80 | 0.09 |
| above 4.00 | 3002 | 0.83 | 0.05 |

The step is at 1.25, so `HgamInterpolationWarning` is given below it (`MIN_RESIDUAL_DF`). It comes only when the scale is
estimated, and the fit's numbers do not change. A separate set of 2390 designs of 6 to 30 rows shows the same pattern. So does a discrete `bam`, checked on about 75 of these designs.

## Rules that were measured and not used

- **A row count.** "Under 40 rows" would warn on 667 of the 1388 fits to reach these 15.
- **More coefficients than rows.** It would warn on 553 of them. The other fits with `p >= n` cover the truth as well as
  those with `p < n` (0.84 and 0.79 of rows on the general designs).
- **A lower REML score somewhere else.** Searching again from other starting points finds a lower score, and a fit more than
  0.1 standard errors away, for 46 of 834 general fits. mgcv stops at the same point as hgam, without a warning, and
  its own score is lower at the other point too. But the fit given is usually the better one: it is closer to the truth in
  30 of 46, and covers it as well as the rest do (0.87 of rows). The lower score often belongs to a fit running off to
  interpolate the data. A warning there would mostly be a false alarm.

## Fits that stop with an error

- 117 of the 1548 stop, or stop at `predict(se_fit=True)`. mgcv fails, hangs or warns on most of them too. The message
  names the term and the remedy (a smaller `k`). Where no covariance can be formed, a step-failure warning came first.
- On 9 of them mgcv converges without a warning, so hgam refuses more than it must (`docs/DEFERRED.md`).

## 0.6.0 against 0.6.1

The same 1548 designs, for the changelog: 1244 fit in both, 1158 of them bit for bit the same. 74 move by up to 6.3e-4 on
the linear predictor and 12 by more (0.057 to 160, at most 8 standard errors, 13 to 28 rows). 0.6.0 gave a step-failure
warning on 11 of the 12. The twelfth (binomial, 26 rows) is now within 1e-7 of mgcv. 187 stopped in 0.6.0 and fit now. 9 fit
in 0.6.0 and stop now; mgcv converges on 2 of those, and 0.6.0 agreed with it there (9.8e-6 and 5.1e-5 on
the linear predictor; the second has no residual degrees of freedom). On the other 7 mgcv takes up to 92 s and ends in a
step failure, far from the true curve.

Judged by 0.6.0's own results, five usable fits were lost. 0.6.0 gave these without a warning, with residual degrees of
freedom to spare:

| Design | Rows | 0.6.0: residual df | 0.6.0: rows within 2 se of the truth | mgcv |
|---|---|---|---|---|
| `P1/d` | 16 | 7.1 | 0.75 | converges, same fit |
| `P96/d` | 28 | 15.0 | 0.68 | step failure |
| `P98/d` | 22 | 16.5 | 1.00 | step failure |
| `P147/d` | 52 | 46.2 | 1.00 | step failure |
| `P159/d` | 39 | 28.9 | 0.67 | step failure |

The other four were no use in 0.6.0 either: three gave a step-failure warning, and `P132/amt` had no residual degrees of
freedom. On `P1/d`, 0.6.0's bound of 0.01 on the smoothing parameter had turned the search away from interpolating the
data, where the REML score is lower. 0.6.1 goes there and stops.

## Getting the five back

Since section 80, a search that ends at its lower bound is run once more with 0.6.0's bound of 0.01, and the result is kept
only if it ends inside that bound, with mgcv's step-failure warning where the last steps fail. On the 9276 designs 497
searches end there. 9 come back without a warning: the five above and four others of 9, 10, 13 and 35 rows. They leave at
least 4.5 residual degrees of freedom, and hold the truth within two standard errors on 0.67 to 1.00 of their rows. `P24/d`
(15 rows, 0.40) comes back with the step-failure warning it had in 0.6.0. The other 487 are refused as before, because the
second search ends at its own bound too or fails. Those counts are for OpenBLAS's SkylakeX kernel. Under its Haswell
kernel the same 10 come back, but `P1/d` and the 13-row one carry the warning as well: near such a flat minimum rounding
decides whether the last steps succeed. OpenBLAS picks the kernel by processor, and GitHub's runners vary. A looser inner
convergence test was measured and left out (`docs/DEFERRED.md`). Started at a
smoothing parameter of 100 throughout, mgcv converges without a warning to the same fit on all five. The 8570 designs that
fitted in 0.6.1 give the same numbers and warnings, bit for bit.
