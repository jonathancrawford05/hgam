# Changelog

All notable changes to hgam. Versions follow [Semantic Versioning](https://semver.org/); before 1.0 a minor
release may change the API.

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
