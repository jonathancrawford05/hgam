# Changelog

All notable changes to hgam. Versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor
release may change the API.

## 0.2.0

Speed and large data. The discrete `bam` path now fits the exit model at 30 million rows inside 8 GB, without
moving any key result: every fixture test of 0.1.0 still passes at its gates.

Run time depends on how many rows share their binned covariates. Times below are on one thread.

- **Many shared rows**, as experience data with whole-year ages and durations have: faster than mgcv. On the
  whole-year benchmark frame at 3 x 10^7 rows, 688 s against mgcv 1.9.1's 1849 s (tier 1). On SOA ILEC data
  from 10^6 to 3 x 10^7 rows, 0.17 to 0.58 of mgcv 1.9.4's time.
- **Almost every row distinct**, as in the synthetic benchmark frame (tier 3, mgcv 1.9.4): slower than mgcv at
  10^6 and 10^7 rows, 1.10 and 2.53 times its time.

### Large data

- The discrete fit no longer builds the n x p design. As mgcv's `bgam.fitd` does, it keeps the binned marginal
  designs and an index per row, and forms X beta (`Xbd`), X'WX and X'Wz (`XWXd`, `XWyd`) and the diagonal of
  X V X' (`diagXVXd`) from them.
- Where at most 90% of the rows are distinct, the cross products run on the distinct rows only, with weights
  summed over the repeats.
- Optional compiled loops for `XWXd` and `XWyd`: install the extra `hgam[fast]` (Numba). Without it, the same
  products run in NumPy.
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
