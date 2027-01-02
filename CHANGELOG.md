# Changelog

All notable changes to hgam. Versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor
release may change the API.

## Unreleased

### Fixed

- **`bam` on little data no longer loses part of a straight-line effect.** Where a smooth's true effect is a straight
  line its smoothing parameter can become very large, and hgam then lost the line itself to rounding and dropped it
  from the fit, mostly without a warning. In 500 made-up fits with straight-line effects this met 18 of 100 at 50
  rows, 9 at 100, 2 at 200 and none at 500 or 2,000. The linear predictor was then off by up to 6.7 standard errors,
  and the standard errors by up to 70%. What counts is the information and not only the rows: one of 40 Poisson fits
  with 20 events in 5,000 rows was wrong too. `bam` now fits in the coordinates mgcv uses, in which the line stands
  apart from the penalty, and agrees with mgcv on every one of these on which mgcv converges.
- **`bam` with `cr` knots that you set very far apart no longer adds wiggle.** With `knots=` at 0, 1, 2, 4, 10, 100,
  1000, 5000, for example, hgam took part of the penalty for rounding and fitted one or more extra free coefficients,
  without a warning: 3.0 degrees of freedom for a straight line where mgcv has 2.0. `bam` now takes the penalty's rank
  from the basis, as mgcv does. With `select=True`, and in `gam(method="REML")`, fits with such knots can still differ
  from mgcv. With default knots no case is known.
- **What changes in a `bam` fit that already worked:** it moves by rounding, and is closer to mgcv than before. Of 332
  harder designs (6 to 107 rows), 65 change by more than that, all of 86 rows or fewer, and every fit on which both
  programs converge now agrees with mgcv. The edf per term now comes from the fit itself, as in mgcv, and not from a
  second solve.
- **`bam` no longer stops with `LinAlgError: Singular matrix`, or gives wrong degrees of freedom per term, where every
  row of a factor level has prior weight 0.** With weight 0 on the first level nothing stopped, but `summary()` could
  show a wrong edf: by up to 1 on a smooth in the fits tried, and by any amount on a factor. The fit, its standard
  errors and its total edf were right. The error could also meet a fit on very few rows that ends with almost no
  smoothing, on some processors.
- One smooth per level (`by=`) with a level of weight 0 still can't be fitted, and now says so.

## 0.6.2

Two changes for very small grids: a warning where a fit's standard errors can't be trusted, and five fits that 0.6.1
stopped on. A fit that worked in 0.6.1 keeps its numbers, but may now come with the new warning. Every fixture test of
0.6.1 still passes at its gates.

### Added

- **A warning when a fit leaves almost nothing to estimate its scale from.** On a very small grid, nearly always one with
  fewer rows than coefficients, a fit can pass through every value. Its standard errors and p-values then come out far too
  small, and neither hgam nor, usually, mgcv said so. `gam` and `bam` now give `hgam.errors.HgamInterpolationWarning` when
  a family with an estimated scale (gaussian, Gamma, the quasi families) has fewer than 1.25 residual degrees of freedom
  left. The numbers do not change. How the line was chosen: `docs/findings/0007-very-small-grids.md`.

### Fixed

- **Five usable fits that 0.6.1 stopped on work again.** On some very small grids the REML score keeps falling towards a
  fit through every value, and has a proper minimum as well. 0.6.1 followed the score down and raised an error. When that
  happens `gam(method="REML")` now searches once more with 0.6.0's limit on the smoothing parameter (0.01), and keeps the
  result only if it ends inside that limit. mgcv reaches the same minimum on all five, within 1.1e-5 on the linear
  predictor: on one from its own starting point, on the others when started elsewhere. On some processors rounding stops
  the 16-row fit just short of it, up to 0.0014 away (under 1% of its standard error), and it then comes with mgcv's
  step-failure warning, as it could in 0.6.0. Almost all other fits that stop with an error still do, and a fit that
  worked in 0.6.1 is not touched.

### Changed

- The error for a fit with no residual degrees of freedom at all now says what to do.

### Known differences

- Where a fit passes through every value, with under 0.0001 residual degrees of freedom left, its standard errors can
  miss mgcv's by more than 1%, the limit hgam holds its tests to: by 3.3% and 7.0% on the two such fits tested. mgcv's
  own largest standard error there falls by a factor of more than 50 as its convergence tolerance is tightened, so there
  is no stable value to match. Both fits come with the new warning.

## 0.6.1

Two fixes to `gam(method="REML")`, which stopped with an error on data mgcv fits. There is no new API, and `bam` fits are
unchanged. Every fixture test of 0.6.0 still passes at its gates.

### Fixed

- **`gam(method="REML")` no longer stops on counts or amounts far from 1.** A Poisson, quasi-Poisson or `Gamma(link="log")`
  model without an offset raised `array must not contain infs or NaNs`, or said that the fit at the starting point did
  not converge, once the largest values passed about 70 to 100. Such a fit now starts as mgcv's does, and halves a step
  that diverges. `bam` was not affected.
- **`gam(method="REML")` no longer refuses a smoothing parameter below 0.01.** mgcv has no such limit. It stopped fits on
  very sparse grids and gaussian fits with little noise. The limit is now 1e-8, and the message at it says what to do.

With both, every one of 400 made-up fits on very sparse grids that mgcv fits also fits here (292 before). A fit that worked
keeps its numbers bit for bit, unless its search had tried a smoothing parameter below 0.01 or met one of these failures
on the way. On those 400 such fits move by up to 6.3e-4 on the linear predictor, towards mgcv.

*Corrected after the release:* 6.3e-4 is not a limit. On 1548 other made-up fits, most with fewer than 100 rows, 1244 fit in
both versions and 12 of them, with 13 to 28 rows, move by more, up to 8 standard errors. 0.6.0 had warned of a step failure
on 11 of the 12. The other one is now within 1e-7 of mgcv. Also, 187 fits that stopped with an error now work, and 9 that
worked now stop with one. Five of those 9 were usable fits that 0.6.0 gave without a warning (16 to 52 rows). mgcv gives
one of the five and ends the other four in a step failure.

### Known differences

- At the default tolerance a few `Gamma(link="log")` fits differ from mgcv by more than 1e-3 on the linear predictor,
  the limit hgam holds its tests to: 6 of 104 made-up fits, all of which stopped with an error before, by at most 3.9e-3,
  which is under 4% of a standard error. The two searches stop at slightly different points. With
  `control={"newton": {"conv.tol": 1e-12}}`, and the same in mgcv, those fits agree to 5.2e-6.

## 0.6.0

A large discrete `bam` fit can use several threads, needs less memory at 30 million rows, and is faster. The numbers of a
one-thread fit are 0.5.1's bit for bit on the made-up frames compared. Every gate of 0.5.1's fixture tests still holds.

### Added

- **Threads.** `hgam.bam(..., nthreads=k)` forms the weighted cross products, the main cost of a large fit, on k threads.
  The result is the same bit for bit at every k. It needs `hgam[threads]`, and works with or without `hgam[fast]`.
- **`predict(..., se_fit=True, n_threads=k)`** does the same for the standard errors of a discrete `bam` fit on new data,
  as `n.threads` does in mgcv's `predict.bam`. More than one thread is refused where it would do nothing.

### Changed

- **`nthreads=k` no longer means k threads for the math library (BLAS).** Until 0.5.1 it did, which helped little and
  could change a fit's last digits. With `hgam[threads]`, BLAS now stays on one thread while a fit runs, whatever k is, so
  a fit at k > 1 can differ from 0.5.1's in its last digits and equals the one at `nthreads=1`. Without
  `hgam[threads]`, nothing changes: `nthreads` above 1 is refused, and `OPENBLAS_NUM_THREADS=1` still has to be set.
- **Less memory.** The default fit of the made-up frame at 30 million rows peaks at 6.6 GB, against 7.8 GB for 0.5.1.
- **A faster linear predictor.** A discrete `bam` fit works it out for interactions such as `ti()` in about a third of
  the time. As a whole that step takes a little under half the time it did, and is about 6% of a one-thread fit.

### Against mgcv

Time for the same fit as a share of mgcv 1.9.4's (`bam(discrete = TRUE)`), on the made-up benchmark frame, on GitHub's
4-core machines with the math library on one thread on both sides. Below 1, hgam is faster.

| rows | one thread, default install | four threads, `hgam[fast]` with `kernel_all_rows=True` |
|---|---|---|
| 100,000 | 0.68 | |
| 1 million | 0.75 | 0.73 |
| 10 million | 1.23 | 0.66 |
| 10 million, ages and policy years in whole years | 0.16 | |

On one thread and 10 million mostly distinct rows, hgam is still 23% slower than mgcv. Four threads with `hgam[fast]` is
the faster choice there. The 30 million row fit was run for hgam alone, because mgcv did not finish it on that machine.

The benchmark now runs hgam and mgcv in turn on one machine, in three pairs, and judges the median ratio.

## 0.5.1

Two fixes to REML `gam` fits whose design holds a direction the data cannot identify. Only fits that gave an
`HgamRankDeficiencyWarning` in 0.5.0 can change. There is no new API, and discrete `bam` fits are unchanged. Every
fixture test of 0.5.0 still passes at its gates.

### Fixed

- **The smoothing-parameter search of a REML `gam` with a redundant coefficient starts where mgcv's does.** A model
  such as `f + s(x) + s(x, by=f)` holds a direction the data cannot identify. mgcv takes its starting values from the
  whole design; hgam took them after leaving a redundant column out, which could move every start by a factor of 10
  and stop the search in another place. Fits of these models can change. On 24 made-up data sets near the threshold,
  the largest difference from mgcv on the linear predictor falls from 0.49 to 2.5e-4, with two over 1e-3 before and
  none now.
- **A `ti()` column that mgcv deletes is deleted.** mgcv's `gam.side` removes a column of an interaction when neither
  the data nor a penalty can tell it from the main effects, which happens on some sparse grids. hgam kept the column
  and dropped a coefficient inside each fit, with an `HgamRankDeficiencyWarning`. Now the column is not in the model:
  `coef_full` and the coefficient names are one shorter, as in mgcv, and there is no warning for it. On 153 made-up
  sparse grids the starting values and the deleted columns are mgcv's on every one, and the largest difference on the
  linear predictor falls from 0.044 to 8.4e-5.

### Added

- mgcv fixtures for `ti()` beside its main effects on a grid with gaps, such as attained age by duration with a
  limited range of issue ages (`make_fixtures.R` section 77). hgam keeps the interaction's columns there, as mgcv has
  since 1.9-2. mgcv 1.9-1 and earlier delete some of them, so a comparison with one of those versions shows a
  different model (ADR 0006).

### Documentation

- **Prefer `bs="ts"` to `bs="cs"` where a result has to be reproduced.** mgcv shrinks the two unpenalised directions
  of a `cs` smooth by different amounts, and rounding in the eigendecomposition decides which gets which. hgam and
  mgcv can therefore fit different `cs` models to the same data, and so can mgcv on two machines. The effect was
  documented as about 2e-3 on the linear predictor; on made-up age by duration data with about 18,000 deaths it is up
  to 0.08 (about 0.2 standard errors), and more with fewer deaths (`docs/DEFERRED.md`). `ts` shrinks both directions
  equally and has no such choice. No code change.

## 0.5.0

Standard errors that allow for the uncertainty of the smoothing parameters (`unconditional=True`) are held to mgcv
on a REML `gam` and are new on a discrete `bam`. Checking them found and fixed two errors on the REML `gam` path. On
the fits measured they moved unconditional standard errors by up to 0.36%, and two `select=True` fits with `sz`
terms by less than this project's gates (`docs/PRIORITIES.md`). Discrete `bam` fits are unchanged. Every fixture
test of 0.4.0 still passes at its gates.

### Fixed

- **`vcov(unconditional=True)` and unconditional standard errors of a REML `gam` follow mgcv.** hgam's `Vc`
  included the derivative of the working weights, which mgcv's `Vb.corr` leaves out, and with an estimated scale it
  regularised a different Hessian from mgcv's `gam.fit3.post.proc`. Measured size: up to 3.0% of the largest
  element of `Vc - Vp`, up to 0.36% on a standard error. Now held to mgcv over the REML fixtures
  (`make_fixtures.R` section 75).
- **The derivatives of the REML score's `log|S|+` term with several penalties on one smooth** (`sz` with
  `select=True` most of all). hgam dropped a block mgcv keeps, so the search could stop early along a flat
  direction. Two fixture fits move: `s(x) + s(f, x, bs="sz")` with `select=True`, without and with `f`, from
  6.6e-5 and 3.0e-5 to under 1e-10 of mgcv on the linear predictor, and two smoothing parameters in each that were
  off by a factor of up to 2.4. Every key result was inside its gate before. Only REML `gam` fits are affected, not discrete `bam`.

### Changed

- **`vcov(unconditional=True)` is refused for a REML `gam` with an `fs` term.** Rounding decides the order of two
  of its columns, in mgcv as in hgam, and the correction depends on that order (up to 17% on a standard error).
  `vcov()` and conditional standard errors are unaffected.

### Added

- **`vcov(unconditional=True)` for a discrete `bam`**, and `predict(..., se_fit=True, unconditional=True)`: the
  covariance that adds the uncertainty of the smoothing parameters, as mgcv's `bgam.fitd` forms it. 0.4.0 refused
  both. Held to mgcv on 92 discrete fits (`make_fixtures.R` section 76: every basis and family of the discrete
  path, `select=True`, random effects, a fixed scale, weights and offset, a rank-deficient formula), standard
  errors to 6e-7 relative, and on the exit model's `Vc` to 2e-5. mgcv's own `predict` on a `bam` silently ignores
  `unconditional = TRUE`; hgam's does not.
- mgcv fixtures for the REML score's Hessian, the derivatives of the linear predictor, the working weights and
  `log|S|+` in the log smoothing parameters, and `Vc` (section 75).

## 0.4.0

The follow-ups to 0.3.0, planned as 0.3.1 and released as 0.4.0 because they add API and change results.
`select=True` beside a factor `by` is held to mgcv over `k` 5 to 20 with default knots, now also for
quasibinomial, and is refused where measured draws miss (supplied knots, quasipoisson with an estimated scale);
the null deviance, deviance explained and `r.sq` follow mgcv on each path. Every fixture test of 0.3.0 still
passes at its gates.

### Changed

- **`select=True` with `s(x, bs="cr")` beside `s(x, bs="cr", by=f)` is accepted at any `k` from 5 to 20** with
  mgcv's default knots, for quasipoisson/log at a fixed `scale` and now quasibinomial/logit, in a discrete `bam`.
  `make_fixtures.R` section 70c repeats section 70's draws over that grid: every one of the 1,440 accepted draws
  (quasipoisson 640 plus 160 at mixes of 9 and 11, quasibinomial 640) meets every key-result gate. Both smooths of a
  covariate share one `k`, apart from the measured mixes of 9 and 11.
- **Supplied knots, and quasipoisson with an estimated scale, are now refused in that setting, at `k = 10` too**
  (0.3.0 accepted both without measuring them). Section 70c found draws that miss in each: 2 of 2,560 quasipoisson
  draws with supplied knots, 30 of 1,920 quasibinomial ones, and 1 of 640 quasipoisson draws with the scale
  estimated, with nothing the allowlist can see to separate them (ADR 0005, amendment 1). The production formula
  passes its own knots, so it still needs `allow_unverified_select=True`, as in 0.3.0.

### Fixed

- **A discrete `bam` with a constant offset or constant prior weights fits** instead of being refused.
  `discrete.mf` pads such a column with R's `sample()`, which draws from `1:floor(v)` when the one value `v` is at
  least 1; hgam now does the same. Held to `make_fixtures.R` section 74 (offsets of `log(2)` and `log(5)`, constant
  weights, `offset=`, and `sample()`'s draws themselves). Any other numeric column with one value (a covariate, a
  numeric `by`, the response) is still refused.
- **The null deviance follows mgcv on each path**, so `deviance_explained` matches mgcv's. A discrete `bam` fit now
  takes the null deviance at the prior-weighted mean of `y` and ignores the offset, as mgcv's `bam` does; a `gam`
  fit keeps refitting the intercept with the offset, as mgcv's `gam` does. The offset-aware null is still reported
  on both paths as `summary().null_deviance_with_offset`. Held to `make_fixtures.R` section 73.

### Added

- `hgam.bam(..., allow_unverified_select=True)`, the diagnostic switch the front end's `gam` already had.
- `summary().r_sq`, `summary.gam`'s adjusted `r.sq`, printed beside deviance explained (section 73).
- The benchmarks record the residual and null deviance, deviance explained and `r.sq` on both sides, and
  `benchmarks/compare.py` reports them beside the key results (not gated).

## 0.3.0

The production specification. A quasipoisson mortality formula with two random effects, a numeric `by` on one of
them, an ordered-factor `by`, numeric slopes, an offset beside prior weights, `select=True` and a fixed scale now
fits as written through `hgam.bam(..., discrete=True)`, held to mgcv, at 9 x 10^6 rows inside 8 GB. The fixtures
hold `select=True` beside a factor `by` at `k = 10` (`make_fixtures.R` section 70); at other `k` it still needs an
unverified switch, although the production validation at `k = 9` and `k = 11` agrees with mgcv (see Known
limitations). Every fixture test of 0.2.0 still passes at its gates. 0.3.0 is the code of `0.3.0rc1`, validated
on production data (below).

The formula, on the production-shaped synthetic frame (`benchmarks/production_frame.py`; 100 companies, 1000
treaties): `deaths ~ Smoke + Pfd_NTelite_Eff + Pfd_NTpref_Eff + Pfd_TBpref_Eff + s(age, bs="cr") + s(age,
by=Smoke_o, bs="cr", m=1) + s(duration, bs="cr") + s(duration, by=Smoke_o, bs="cr", m=1) + s(log_Face_C, bs="cr")
+ ti(AA, Dur, bs="cr") + ti(AA, log_Face_Ct, bs="cr") + s(company, bs="re") + s(company, bs="re", by=prefWO) +
s(company_treaty, bs="re") + offset(log_exposure_adj)`, quasipoisson, `weights=exposure_adj`, `discrete=True`,
`select=True`, `scale=1.25`: 1282 coefficients, 19 smoothing parameters.

Times below: one thread, the default install (no `[fast]`), mgcv 1.9.4 in the pinned image, the `bench` workflow
with `frame: production` at `cc7f09e` (tier 3; the release commit changes no code), the median of three fits after
a warm-up.

| n | hgam | mgcv | hgam / mgcv | peak memory, hgam / mgcv |
|---|---|---|---|---|
| 10^6 | 52.1 s | 29.4 s | 1.77 | 1114 / 1720 MB |
| 9 x 10^6 | 395 s | 367 s | 1.08 | 5720 / 10030 MB |

Every key result met its gate at both sizes: eta, standard errors, per-term edf and `summary()`'s smooth-term rows
(Ref.df exact, Chi.sq 1.2e-11 and 8.5e-7 relative at worst), the `re` rows included. At 10^5 rows the fit is held to
mgcv's at every gate by the fixture tests.

### Terms and options

- `s(x, bs="re")` in a discrete `bam` runs on the compact design: its margin is the identity on its levels, and
  X'WX is accumulated by index as mgcv's `XWXd` does, so a random effect of a thousand levels never forms an n x p
  design. `predict` takes `predict.bamd`'s path with it.
- A numeric `by` on `re` (`s(g, bs="re", by=w)`), in `gam`, in a discrete `bam` and in `predict`.
- Numeric parametric terms (slopes) in `gam` and on the compact design.
- A factor `by` on `cr` on the compact design.
- An ordered factor as a smooth's `by` (`Factor(..., ordered=True)`): as `smoothCon` does, the first level is
  dropped, leaving one difference smooth per remaining level (ADR 0004). An ordered parametric main effect
  (`contr.poly`) stays refused.
- `m=` on `cr` is accepted and, as in mgcv, has no effect: mgcv's `cr` constructor never reads it (ADR 0003).
- A fixed scale, `hgam.bam(..., scale=phi)`, for a discrete quasipoisson fit: `bgam.fitd`'s known-scale branch;
  `summary`, `vcov` and `predict` use the fixed scale.
- A formula offset beside prior weights in a discrete `bam`. As in mgcv, `predict` ignores an `offset=` argument.
- `select=True` in a discrete `bam` beside one two-level factor-`by` `cr` smooth of the same covariate (40 of 40
  draws at every gate). The REML `gam` path, more levels, a second `by` and `ti` stay refused.
- `summary()` reports the smooth-term rows of `re` terms (`recov`'s `re` branch, `reTest`).

### Large data

- A discrete fit with a term the compact design does not port (today `te`, `t2`, `tp`) is refused by name, with
  the estimated size, when its dense n x p design would exceed 256 MiB, instead of trying to allocate it.
- The indexed X'WX writes the weighted rows once and scatters them through a sparse matrix on the index, without
  a per-chunk sort or copy, and folds a numeric `by` on `re` into the weights.

### Benchmarks

- `benchmarks/production_frame.py` and `production_frame.R` build the production-shaped frame in both languages,
  equal up to 9 x 10^6 rows, and fit the formula above; `bench.yml` runs them with `frame: production`, and
  `compare.py` gates them (2.5x mgcv's time; 8 GB at 9 x 10^6 rows; the smooth-term rows).

### Validated on production data

`0.3.0rc1` from PyPI fitted the full production formula as written on a production mortality dataset of about
9 x 10^6 rows against mgcv 1.9-4, on the exact frame mgcv fitted, with the formula, knots, factor levels and
fixed scale read from the mgcv fit, compared row by row:

- eta: max |difference| 2.1e-8 on 1000 evenly spaced rows (gate 1e-3); 4.3e-8 on all rows, median 1.7e-9.
- Coefficients, matched by name: max |difference| 3.4e-8, every random-effect level included.
- Per-term edf and log10 smoothing parameters agree to 4 decimal places on every smooth, the random effect
  terms included. Residual deviance is equal on both sides.
- Fit time 1.50x mgcv's (gate 2.5x). 0.2.0 raised `MemoryError` on this data.

### Known limitations

Both are planned for 0.3.1.

- **`select=True` with `s(x, bs="cr")` beside `s(x, bs="cr", by=f)` at `k` other than 10** is refused unless
  `allow_unverified_select=True` is passed, a diagnostic switch whose fits are not held to an mgcv fixture.
  `k = 10` is the setting `make_fixtures.R` section 70's draws measured. Production uses `k = 9` and `k = 11`,
  so its validation above passed the switch; there edf and log10 smoothing parameters agree with mgcv to 4
  decimal places. 0.3.1 re-runs section 70's draws at those `k` and widens the allowlist where every draw meets
  every gate.
- **Null deviance in `bam()` summaries differs from mgcv when there is an offset.** mgcv's `bam()` takes the
  null deviance at the prior-weighted mean of `y` and ignores the offset (`bam.r`:
  `sum(family$dev.resids(y, weighted.mean(y, w), w))`); mgcv's `gam()` refits the intercept with the offset.
  hgam uses the offset-aware null on both paths, so `deviance_explained` from a `bam` fit with an offset differs
  from mgcv's (by about 3 percentage points on the production validation; the residual deviance is equal, so the
  gap is all in the null deviance).
  Fitted values, predictions, standard errors, edf, smoothing parameters and p-values are unaffected. 0.3.1
  follows mgcv on each path, keeps the offset-aware null under its own name (the meaningful baseline for a rate
  model with an exposure offset), checks `summary()`'s adjusted R-squared the same way, and holds both to an mgcv
  fixture with an offset on `gam` and on `bam`.

## 0.2.0

Speed and large data. The discrete `bam` path now fits the exit model at 30 million rows inside 8 GB, without
moving any key result: every fixture test of 0.1.0 still passes at its gates.

Run time depends on how many rows share their binned covariates. Times below are from the final ladder at the
release head: one thread, the default install (no `[fast]`), mgcv 1.9.4 in the pinned image, the `bench`
workflow (tier 3), medians of three fits after a warm-up.

| frame | n | hgam | mgcv | hgam / mgcv |
|---|---|---|---|---|
| synthetic (almost every row distinct) | 10^5 | 5.6 s | 5.2 s | 1.09 |
| synthetic | 10^6 | 34.3 s | 72.9 s | 0.47 |
| synthetic | 10^7 | 835 s | 674 s | 1.24 |
| synthetic | 3 x 10^7 | 1082 s, 7807 MB peak | could not fit on the runner | |
| whole years | 10^7 | 59.7 s | 344 s | 0.17 |

Every key result met its gate at every rung both sides fit. At 3 x 10^7 rows the 7807 MB peak leaves about 5%
headroom under the 8 GB gate.

On SOA ILEC data (2012-19) with whole-year ages, re-run at the release head on Jonathan's machine (one thread,
mgcv 1.9.4), hgam took 0.58 of mgcv's time at 10^5 rows, 0.22 at 10^6 and 0.17 at 10^7, with every key result
passing. With `[fast]` it took 0.47, 0.20 and 0.16. A frame of 57,104 aggregated cells, below the benchmark's
sizes, took 1.27 times mgcv's time.

### Large data

- The discrete fit no longer builds the n x p design. As mgcv's `bgam.fitd` does, it keeps the binned marginal
  designs and an index per row, and forms X beta (`Xbd`), X'WX and X'Wz (`XWXd`, `XWyd`) and the diagonal of
  X V X' (`diagXVXd`) from them.
- Where at most 90% of the rows are distinct, the cross products run on the distinct rows only, with weights
  summed over the repeats.
- Optional compiled loops for `XWXd` and `XWyd`: install the extra `hgam[fast]` (Numba). Without it, the same
  products run in NumPy. With the extra, the loops run where the rows repeat (the distinct-row reduction is on).
  `hgam.bam(..., kernel_all_rows=True)` runs them on every row. That pays on large frames whose rows are mostly
  distinct: on the synthetic frame at 10^7 it took 454 s against 659 s on the default path (tier 3, one
  thread), at 4.3 GB against 2.5 GB peak. It does not pay at 10^6: 61 s against 63 s, at twice the memory.
  The 8 GB memory figure applies to the default configuration only. The first fit after install spends
  about 2 s compiling the loops, which Numba then caches on disk. Results differ from the default path only
  in summation order, inside every key-result gate.
- Covariate binning (`discrete.mf`'s `compress.df`) no longer sorts an n x 1 array as rows, and drops a
  repeated unique-rows pass: 250 s to 20 s at 10^7 rows, with identical output.
- `predict` on a discrete fit takes `predict.bamd`'s path through the compact design, for eta and its standard
  errors, when every term is one the compact design covers (cr, cr with a numeric `by`, two-margin `ti`, sz,
  factors and two-factor interactions). Other discrete fits predict as in 0.1.0.
- Memory: the fit reads float64 columns of the caller's frame without copying them and holds the row index as
  int32. On the large-frame benchmark at 3 x 10^7 rows (whole-year covariates, one thread, tier 1), the process
  peaked at 7278 MB.

### Fitting

- The logit, cloglog and log links are R's (`make.link`, with its bounds on mu), so a fit no longer stops on a
  non-finite deviance when cloglog's mu reaches 1.
- The fast-REML step factors the penalised Hessian with `Sl.fitChol`'s pivoted Cholesky and mgcv's rank drop,
  so a nearly singular Hessian fits as in mgcv.

### Benchmarks

- `benchmarks/large_frame.py` and `large_frame.R` build the same synthetic frame (optionally with whole-year
  covariates) and record one fit on each side; `benchmarks/compare.py` judges the two records against the gates.
- `benchmarks/compare_private.py` and `compare_private.R` do the same on a CSV of your own data and print only
  gate margins, times and peak memory.

## 0.1.0

First release. hgam ports the hierarchical-GAM core of R's mgcv (Simon N. Wood) to Python, and every ported piece
is held to mgcv's own output on fixtures generated in a pinned mgcv 1.9-4 image. Anything not ported is refused by
name with `NotImplementedError`; nothing is accepted and ignored.

### Fitting

- `hgam.gam(formula, data, method="REML")`, mgcv's `gam(method = "REML")`, with mgcv's `newton` outer iteration.
  `control={"newton": {"conv.tol": ...}}` follows `gam.control`.
- `hgam.bam(formula, data, method="fREML", discrete=True)`, mgcv's `bam(method = "fREML", discrete = TRUE)`,
  including `discrete.mf`'s covariate binning and R's random number stream for its padded frame.
  `nthreads=` caps BLAS threads with the optional `hgam[threads]` extra.
- Formulas are written as in mgcv, as a string; a response `a / b` is evaluated as `model.frame` does.
  Prior weights, offsets, user-supplied `knots`, `select=TRUE`, parametric terms and factor interactions.
  Unused factor levels are dropped as `model.frame(drop.unused.levels = TRUE)` does.

### Terms

- Bases: `cr`, `cs`, `tp`, `ts`, `ps`, `cc`, `re`.
- Constructions: `ti`, `te` and `t2` on two `cr` margins (`ti` needs `bs="cr"` written, since mgcv's default
  margin is `tp`); `s(f, x, bs="sz", xt=list(bs="cr"))`;
  `s(x, f, bs="fs", xt="cr")`; numeric and factor `by=` on every basis above.

### Families

- binomial (logit, cloglog), poisson (log), gaussian (identity), Gamma (log, inverse, identity),
  quasipoisson (log), quasibinomial (logit).

### Inference

- `predict` on new data, with standard errors (a discrete fit re-bins as `predict.bamd` does).
- `summary()`: the parametric and smooth-term tables of `summary.gam`, smooth-term p-values from `psum.chisq`
  (Davies' algorithm).
- `vcov()`: `vcov.gam`'s `Vp` and `Ve`.
- `gam_check()` and `k_check()`: `gam.check`'s report and `k.check`'s basis-dimension test, without plots.

### Known limits

- `gam`: only `method="REML"` (mgcv's default `GCV.Cp` and `ML` are refused). `bam`: only `discrete=TRUE`.
- `fs` on its default `tp` base is refused: mgcv's own fit there depends on rounding in its LAPACK build.
  Write `xt="cr"`.
- Location-scale and extended families, `gamm`, soap films and Markov random fields are out of scope.
- What differs from mgcv outside the key results is listed in
  [docs/DEFERRED.md](https://github.com/jonathancrawford05/hgam/blob/main/docs/DEFERRED.md).
