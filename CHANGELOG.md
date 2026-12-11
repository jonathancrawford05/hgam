# Changelog

All notable changes to hgam. Versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor
release may change the API.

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
