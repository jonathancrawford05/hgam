# Reference fixtures from mgcv. Usage: Rscript oracle/make_fixtures.R <out_dir>
# Each fixture records the mgcv and R versions that produced it. Fixtures made outside the
# pinned oracle image are tier 1 (provisional); CI regenerates them inside the image (tier 3).
suppressPackageStartupMessages({library(mgcv); library(jsonlite)})
out <- commandArgs(trailingOnly = TRUE)[1]; if (is.na(out)) out <- "tests/fixtures"
dir.create(out, showWarnings = FALSE, recursive = TRUE)
meta <- list(mgcv = as.character(packageVersion("mgcv")), r = R.version.string,
             tier = if (nzchar(Sys.getenv("HGAM_ORACLE_DIGEST"))) 3 else 1,
             oracle_digest = Sys.getenv("HGAM_ORACLE_DIGEST"))
last75 <- NULL; all75 <- list()  # section 75c: each REML gam fixture's smoothing-parameter uncertainty (gam_case)
last76 <- NULL; all76 <- list()  # section 76a: the same for each discrete bam fixture (bam_disc_case)
put <- function(name, x) {
  write_json(c(list(meta = meta), x), file.path(out, paste0(name, ".json")), auto_unbox = TRUE, digits = NA,
             matrix = "rowmajor")
  if (!is.null(last75)) { all75[[name]] <<- last75; last75 <<- NULL }
  if (!is.null(last76)) { all76[[name]] <<- last76; last76 <<- NULL }
}

# 1. cr basis with supplied knots: design, penalty and constraint, before and after absorbing the constraint
set.seed(1); x <- sort(runif(40, 1, 21)); knots <- c(1, 2, 3, 5, 10, 21)
raw <- smoothCon(s(x, bs = "cr", k = 6), data.frame(x = x), knots = list(x = knots), absorb.cons = FALSE)[[1]]
abs <- smoothCon(s(x, bs = "cr", k = 6), data.frame(x = x), knots = list(x = knots), absorb.cons = TRUE)[[1]]
put("smoothcon_cr_k6_knots", list(x = x, knots = knots, X = raw$X, S = raw$S[[1]], C = raw$C,
                                  X_absorbed = abs$X, S_absorbed = abs$S[[1]]))

# 2. a small Poisson fit with an exposure offset, REML
set.seed(2); n <- 400
d <- data.frame(age = runif(n, 20, 90), dur = runif(n, 1, 21), expo = round(runif(n, 200, 5000)))
d$deaths <- rpois(n, d$expo * exp(-6 + 0.07 * (d$age - 40) - 0.4 * exp(-d$dur / 4)))
m <- gam(deaths ~ s(age, bs = "cr", k = 8) + s(dur, bs = "cr", k = 5) + offset(log(expo)),
         family = poisson, data = d, method = "REML")
put("gam_poisson_offset_reml", list(data = d, formula = "deaths ~ s(age, bs='cr', k=8) + s(dur, bs='cr', k=5) + offset(log(expo))",
    labels = sapply(m$smooth, function(s) s$label),
    family = "poisson", method = "REML", sp = unname(m$sp), edf = unname(summary(m)$edf), edf_total = sum(m$edf),
    n_coef = length(coef(m)), coef = unname(coef(m)), eta = as.numeric(predict(m, type = "link")),
    reml = as.numeric(m$gcv.ubre), se = as.numeric(predict(m, se.fit = TRUE)$se.fit)))

# 3. the exit test's structure: the target formula on a synthetic frame (structure only, small n)
set.seed(3); n <- 4000
f <- data.frame(AttdAge = runif(n, 1, 95), PolYear = runif(n, 1, 21), StudyYear_C = runif(n, -8.5, 8.5),
                FaceSize = factor(sample(c("Low", "High"), n, TRUE), levels = c("Low", "High")),
                Smoke = factor(sample(c("NS", "S"), n, TRUE, prob = c(.8, .2)), levels = c("NS", "S")),
                ExposCnt = round(runif(n, 200, 5000)))
eta <- -6.2 + 0.075 * (f$AttdAge - 40) + 1.2 * exp(-f$AttdAge / 3) - 0.5 * exp(-f$PolYear / 4) +
  0.1 * sin(f$AttdAge / 12) * cos(f$PolYear / 4) - 0.012 * f$StudyYear_C +
  (f$FaceSize == "High") * -0.2 + (f$Smoke == "S") * (0.6 - 0.007 * (f$AttdAge - 50))
f$DthCnt <- rbinom(n, f$ExposCnt, 1 - exp(-exp(eta)))
my_knots <- list(PolYear = c(1, 2, 3, 5, 10, 21), AttdAge = c(1, 2, 4, 7, 14, 18, 24, 35, 50, 70, 85, 90, 95))
hgam_formula <- (DthCnt / ExposCnt) ~ FaceSize + Smoke + FaceSize:Smoke +
  s(AttdAge, k = 13, bs = "cr") + s(PolYear, k = 6, bs = "cr") + ti(AttdAge, PolYear, k = c(13, 6), bs = "cr") +
  s(FaceSize, AttdAge, bs = "sz", k = 13, xt = list(bs = "cr")) + s(Smoke, AttdAge, bs = "sz", k = 13, xt = list(bs = "cr")) +
  s(FaceSize, PolYear, bs = "sz", k = 6, xt = list(bs = "cr")) + s(Smoke, PolYear, bs = "sz", k = 6, xt = list(bs = "cr")) +
  s(AttdAge, by = StudyYear_C, k = 13, bs = "cr")
b <- bam(hgam_formula, family = binomial(link = "cloglog"), weights = ExposCnt, data = f, knots = my_knots,
         discrete = TRUE, select = TRUE)
put("exit_hgam_formula_structure", list(n = n, n_coef = length(coef(b)), n_smooth = length(b$smooth), n_sp = length(b$sp),
    labels = sapply(b$smooth, function(s) s$label), term_coef = sapply(b$smooth, function(s) s$last.para - s$first.para + 1),
    edf_total = sum(b$edf)))
# 4. The six functions polaris-re ported from mgcv source and M0 moved here (PR #3).
# 4a. tero: bam(discrete = TRUE) moves the margin with the largest bs.dim last (the last one on ties).
tero_cases <- list(c(13, 6), c(6, 13), c(5, 5), c(7, 4, 5), c(7, 4, 7), c(4, 9, 3))
vars <- c("a", "b", "c")
put("tero_margin_order", list(cases = lapply(tero_cases, function(k) {
  v <- vars[seq_along(k)]
  sm <- eval(parse(text = sprintf("ti(%s, k = c(%s), bs = 'cr')", paste(v, collapse = ", "), paste(k, collapse = ", "))))
  out <- mgcv:::tero(sm)
  list(variables = v, k = k, term = out$term, k_out = sapply(out$margin, function(m) m$bs.dim), label = out$label)
})))

# 4b. compress.df: the unique covariate rows bam(discrete = TRUE) works on, and each data row's cell.
# Rows are shuffled by sample(), so only the partition and each row's discretised value are comparable.
cdf <- function(dat, m = NULL) {
  set.seed(8547); xu <- mgcv:::compress.df(dat, m = m); k <- attr(xu, "index")
  num <- function(col) if (is.factor(col)) as.integer(col) - 1L else col
  list(columns = lapply(dat, num), factors = names(dat)[sapply(dat, is.factor)], m = m,
       nr = nrow(xu), index = as.integer(k), row_values = lapply(xu, function(col) num(col)[k]))
}
set.seed(4)
put("compress_df_cases", list(cases = list(
  integer_identity = cdf(data.frame(age = sample(20:90, 3000, TRUE))),
  one_d_at_threshold = cdf(data.frame(x = sample(runif(1000)))),
  one_d_binned = cdf(data.frame(x = runif(1500, 3, 17))),
  two_d_binned = cdf(data.frame(x = runif(12000), z = rnorm(12000))),
  numeric_and_factor = cdf(data.frame(x = runif(2500), f = factor(sample(c("p", "q", "r"), 2500, TRUE)))),
  two_d_given_m = cdf(data.frame(x = runif(3000), z = runif(3000)), m = 400)
)))

# 4c. initial.sp with XX = TRUE: the starting smoothing parameters bgam.fitd takes from diag(X'WX).
set.seed(5); n <- 500
d4 <- data.frame(age = runif(n, 20, 90), dur = runif(n, 1, 21))
G <- gam(age ~ s(age, bs = "cr", k = 8) + s(dur, bs = "cr", k = 5) + ti(age, dur, bs = "cr", k = c(5, 4)),
         data = d4, fit = FALSE)
w <- runif(n, 0.5, 3); XX <- crossprod(G$X * sqrt(w))
pad <- function(S, off, p) { M <- matrix(0, p, p); i <- off:(off + ncol(S) - 1); M[i, i] <- S; M }
blocks <- lapply(seq_along(G$S), function(i) pad(G$S[[i]], G$off[i], ncol(G$X)))
put("initial_sp_xx", list(xx_diag = diag(XX), penalty_blocks = blocks,
    sp = mgcv:::initial.sp(XX, G$S, G$off, XX = TRUE)))

# 4d. Sl.fitChol at fixed log smoothing parameters, on bgam.fitd's own initial re-parameterisation;
# beta and PP are mapped back to the original coefficients as bgam.fitd does.
Sl <- mgcv:::Sl.setup(G)
z <- rnorm(n); f0 <- as.numeric(crossprod(G$X, w * z))
XXr <- mgcv:::Sl.initial.repara(Sl, XX, inverse = FALSE, both.sides = TRUE, cov = FALSE)
fr <- mgcv:::Sl.initial.repara(Sl, f0, inverse = FALSE, both.sides = TRUE, cov = FALSE)
rho <- log(c(2, 0.5, 8, 1.5))
fc <- mgcv:::Sl.fitChol(Sl, XXr, fr, rho = rho, tol = 0)
put("sl_fitchol", list(xx = XX, f = f0, penalty_blocks = blocks, rho = rho,
    beta = mgcv:::Sl.initial.repara(Sl, fc$beta, inverse = TRUE, both.sides = FALSE, cov = FALSE),
    grad = as.numeric(fc$grad), step = as.numeric(fc$step),
    PP = mgcv:::Sl.initial.repara(Sl, fc$PP, inverse = TRUE, both.sides = TRUE, cov = TRUE)))

# 4e. bgam.fitd: bam(method = "fREML", discrete = TRUE) on integer covariates, so the discretisation is
# the identity and the lpmatrix at the data is bam's own design. Exported with bam's own penalties.
bam_case <- function(b, y, offset, weights) {
  X <- predict(b, type = "lpmatrix"); p <- ncol(X)
  S <- unlist(lapply(b$smooth, function(sm) lapply(sm$S, pad, off = sm$first.para, p = p)), recursive = FALSE)
  list(X = X, penalty_blocks = S, y = y, offset = offset, weights = weights, sp = unname(b$sp),
       eta = as.numeric(b$linear.predictors), coef = unname(coef(b)),
       edf = sapply(b$smooth, function(sm) sum(b$edf[sm$first.para:sm$last.para])),
       term_first = sapply(b$smooth, function(sm) sm$first.para), term_last = sapply(b$smooth, function(sm) sm$last.para),
       se = as.numeric(predict(b, se.fit = TRUE)$se.fit), iter = b$iter)
}
set.seed(6); n <- 3000
d5 <- data.frame(age = sample(40:79, n, TRUE), dur = sample(1:15, n, TRUE), expo = runif(n, 5, 40))
d5$y <- rpois(n, d5$expo * exp(-5.5 + 0.05 * (d5$age - 40) - 0.3 * exp(-d5$dur / 3)))
b5 <- bam(y ~ s(age, bs = "cr", k = 8) + s(dur, bs = "cr", k = 5) + offset(log(expo)), family = poisson,
          data = d5, method = "fREML", discrete = TRUE)
put("bgam_fitd_poisson", bam_case(b5, d5$y, log(d5$expo), rep(1, n)))
d5$n <- sample(20:200, n, TRUE)
d5$p <- rbinom(n, d5$n, 1 - exp(-exp(-4 + 0.06 * (d5$age - 40) + 0.2 * sin(d5$dur / 2)))) / d5$n
b6 <- bam(p ~ s(age, bs = "cr", k = 8) + s(dur, bs = "cr", k = 5), family = binomial(link = "cloglog"),
          weights = n, data = d5, method = "fREML", discrete = TRUE)
put("bgam_fitd_binomial_cloglog", bam_case(b6, d5$p, rep(0, n), d5$n))

# 5. gam(method = "REML"): the outer Newton search (newton, gam.fit3.r) on a cr + ti binomial-cloglog model
# with prior weights. Per-term sp and edf, the fitted linear predictor and its standard errors.
# record75 (written by section 75c): at every tenth row, mgcv's unconditional se, and d(eta)/d(rho) as the model
# matrix times m$db.drho (left out with a t2 smooth, whose db.drho is in gam.setup's fit parameterisation and the
# model matrix in its prediction one); and m$outer.info$hess, whose last row and column are log(phi) when the scale
# is estimated. A fixture that holds a tight refit too calls gam_case twice: its first fit is the one recorded.
# When newton ends in "step failed" mgcv keeps its last trial fit, which has no derivatives, so no Vc; whether section
# 11b's fit ends that way is decided by rounding (docs/DEFERRED.md). The record then says so in no_vc.
record75 <- function(m) {
  if (is.null(m$Vc)) { stopifnot(m$outer.info$conv == "step failed"); return(list(no_vc = "step failed")) }
  rows <- seq(1, length(m$y), by = 10)
  t2 <- any(sapply(m$smooth, inherits, "t2.smooth"))
  list(rows = rows, sp = I(unname(m$sp)), hess = as.matrix(m$outer.info$hess), sig2 = m$sig2,
       se_unconditional = as.numeric(predict(m, se.fit = TRUE, unconditional = TRUE)$se.fit)[rows],
       deta_drho = if (!t2) unname((predict(m, type = "lpmatrix") %*% m$db.drho)[rows, , drop = FALSE]))
}
gam_case <- function(m, d, formula, family) {
  if (is.null(last75)) last75 <<- record75(m)
  list(data = d, formula = formula, family = family, method = "REML", sp = unname(m$sp),
       sp_labels = names(m$sp), labels = sapply(m$smooth, function(s) s$label),
       edf = sapply(m$smooth, function(sm) sum(m$edf[sm$first.para:sm$last.para])), edf_total = sum(m$edf),
       n_coef = length(coef(m)), eta = as.numeric(predict(m, type = "link")),
       se = as.numeric(predict(m, se.fit = TRUE)$se.fit), reml = as.numeric(m$gcv.ubre),
       outer_iter = m$outer.info$iter, outer_conv = m$outer.info$conv)
}
set.seed(7); n <- 1500
d7 <- data.frame(age = runif(n, 20, 90), dur = runif(n, 1, 21), n = sample(20:200, n, TRUE))
d7$p <- rbinom(n, d7$n, 1 - exp(-exp(-4.5 + 0.05 * (d7$age - 40) - 0.4 * exp(-d7$dur / 4) +
                                     0.15 * sin(d7$age / 10) * cos(d7$dur / 5)))) / d7$n
f7 <- "p ~ s(age, bs='cr', k=8) + s(dur, bs='cr', k=5) + ti(age, dur, bs='cr', k=c(5, 4))"
m7 <- gam(as.formula(f7), family = binomial(link = "cloglog"), weights = n, data = d7, method = "REML")
put("gam_binomial_cloglog_ti_reml", gam_case(m7, d7, f7, "binomial(link='cloglog')"))

# 6. user-supplied knots (smooth.construct.cr.smooth.spec, smooth.r), as the exit test passes them: one knot
# vector per covariate, shared by its s() term and its ti() margin, so the ti margin k equals the s() k.
set.seed(8); n <- 1500
d8 <- data.frame(age = runif(n, 20, 90), dur = runif(n, 1, 21), n = sample(20:200, n, TRUE))
d8$p <- rbinom(n, d8$n, 1 - exp(-exp(-4.5 + 0.05 * (d8$age - 40) - 0.4 * exp(-d8$dur / 4) +
                                     0.15 * sin(d8$age / 10) * cos(d8$dur / 5)))) / d8$n
k8 <- list(age = c(20, 25, 30, 40, 50, 65, 80, 90), dur = c(1, 2, 4, 9, 21))
f8 <- "p ~ s(age, bs='cr', k=8) + s(dur, bs='cr', k=5) + ti(age, dur, bs='cr', k=c(8, 5))"
m8 <- gam(as.formula(f8), family = binomial(link = "cloglog"), weights = n, data = d8, knots = k8, method = "REML")
put("gam_binomial_cloglog_knots_reml", c(gam_case(m8, d8, f8, "binomial(link='cloglog')"), list(knots = k8)))

# 7. the sz basis (smooth.construct.sz.smooth.spec, smooth.r) with xt = list(bs = "cr"), as the exit test uses it:
# smoothCon's absorbed X and per-level S for a 2- and a 3-level factor at supplied knots, then a REML fit with an
# sz term beside a cr smooth of the same covariate, knots shared by both. No factor main effect: the cr null space
# already holds each level's constant, so adding f makes the model rank deficient (see docs/DEFERRED.md).
set.seed(9); n <- 300
sz_knots <- c(1, 3, 6, 10, 15, 21)
sz_case <- function(levels) {
  ds <- data.frame(x = runif(n, 1, 21), f = factor(sample(levels, n, TRUE), levels = levels))
  sm <- smoothCon(s(f, x, bs = "sz", k = 6, xt = list(bs = "cr")), ds, knots = list(x = sz_knots),
                  absorb.cons = TRUE)[[1]]
  list(x = ds$x, group = as.integer(ds$f) - 1L, n_levels = length(levels), knots = sz_knots, label = sm$label,
       X = sm$X, S = sm$S, rank = sm$rank, bs_dim = sm$bs.dim)
}
put("smoothcon_sz_cr", list(cases = list(two_levels = sz_case(c("a", "b")), three_levels = sz_case(c("a", "b", "c")))))
set.seed(10); n <- 1500
d10 <- data.frame(x = runif(n, 1, 21), f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c")),
                  n = sample(20:200, n, TRUE))
fe <- c(a = 0, b = 0.3, c = -0.2)[as.character(d10$f)]
fs <- c(a = 0.25, b = -0.2, c = 0)[as.character(d10$f)] * sin(d10$x / 3)
d10$p <- rbinom(n, d10$n, 1 - exp(-exp(-4 + 0.08 * (d10$x - 10) + fe + fs))) / d10$n
f10 <- "p ~ s(x, bs='cr', k=6) + s(f, x, bs='sz', k=6, xt=list(bs='cr'))"
m10 <- gam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10,
           knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_sz_reml", c(gam_case(m10, d10, f10, "binomial(link='cloglog')"), list(knots = list(x = sz_knots))))

# 8. a factor main effect beside sz smooths of that factor, the exit formula's shape: structurally rank deficient,
# because each level's constant lies in the cr null space of the sz term. 8a is section 7's model with f added; 8b
# has two sz smooths of one two-level factor, as the exit formula has for FaceSize. mgcv drops the unidentified
# directions in gdiPK (gdi.c), in the basis of totalPenaltySpace (gam.fit3.r); per coefficient edf and the
# coefficient names show which. gam_case's edf covers smooths only, so the factor's own edf is exported too.
rank_case <- function(m, d, formula, knots) {
  edf_param <- sapply(split(m$edf[seq_len(m$nsdf)], m$assign), sum)
  c(gam_case(m, d, formula, "binomial(link='cloglog')"),
    list(knots = knots, rank = m$rank, coef_names = names(coef(m)), coef = unname(coef(m)), edf_coef = unname(m$edf),
         param_labels = attr(m$pterms, "term.labels"), edf_param = unname(edf_param[-1])))
}
f8a <- "p ~ f + s(x, bs='cr', k=6) + s(f, x, bs='sz', k=6, xt=list(bs='cr'))"
m8a <- gam(as.formula(f8a), family = binomial(link = "cloglog"), weights = n, data = d10,
           knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_f_sz_reml", rank_case(m8a, d10, f8a, list(x = sz_knots)))
set.seed(11); n <- 2000
d11 <- data.frame(x = runif(n, 1, 21), z = runif(n, 1, 21), f = factor(sample(c("a", "b"), n, TRUE), levels = c("a", "b")),
                  n = sample(20:200, n, TRUE))
fb <- d11$f == "b"
d11$p <- rbinom(n, d11$n, 1 - exp(-exp(-4 + 0.08 * (d11$x - 10) - 0.3 * exp(-d11$z / 4) - 0.2 * fb +
                                       0.15 * fb * sin(d11$x / 3) - 0.1 * fb * exp(-d11$z / 3)))) / d11$n
f8b <- paste("p ~ f + s(x, bs='cr', k=6) + s(z, bs='cr', k=6) + s(f, x, bs='sz', k=6, xt=list(bs='cr')) +",
             "s(f, z, bs='sz', k=6, xt=list(bs='cr'))")
m8b <- gam(as.formula(f8b), family = binomial(link = "cloglog"), weights = n, data = d11,
           knots = list(x = sz_knots, z = sz_knots), method = "REML")
put("gam_binomial_cloglog_two_sz_reml", rank_case(m8b, d11, f8b, list(x = sz_knots, z = sz_knots)))

# 9. select = TRUE with an sz term (smoothCon's null.space.penalty, smooth.r): sz has one penalty per level, so
# smoothCon takes the need.full branch and appends U U' for the null space of the summed penalties. 9a: smoothCon's
# S list with null.space.penalty = TRUE for a 2- and a 3-level factor; 9b: section 7's model fitted with select = TRUE.
set.seed(12); n <- 300
sz_select_case <- function(levels) {
  ds <- data.frame(x = runif(n, 1, 21), f = factor(sample(levels, n, TRUE), levels = levels))
  sm <- smoothCon(s(f, x, bs = "sz", k = 6, xt = list(bs = "cr")), ds, knots = list(x = sz_knots),
                  absorb.cons = TRUE, null.space.penalty = TRUE)[[1]]
  list(x = ds$x, group = as.integer(ds$f) - 1L, n_levels = length(levels), knots = sz_knots, S = sm$S, rank = sm$rank)
}
put("smoothcon_sz_cr_select", list(cases = list(two_levels = sz_select_case(c("a", "b")),
                                                three_levels = sz_select_case(c("a", "b", "c")))))
m10s <- gam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10,
            knots = list(x = sz_knots), method = "REML", select = TRUE)
put("gam_binomial_cloglog_sz_select_reml", c(gam_case(m10s, d10, f10, "binomial(link='cloglog')"),
                                             list(knots = list(x = sz_knots), select = TRUE)))

# 10. a numeric by on a cr smooth (smoothCon, smooth.r), as the exit formula's s(AttdAge, by = StudyYear_C): the
# penalty is scaled on the un-multiplied X, then X is multiplied row-wise by the by variable; the sum-to-zero
# constraint is dropped because the by variable is not constant (sd(by) > mean(by) * eps * 1000), so the term keeps
# k coefficients. 10a: smoothCon's absorbed X and S at supplied knots; 10b: a REML fit with a bare cr smooth of x
# beside the by smooth, knots shared; 10c: 10b with select = TRUE.
set.seed(13); n <- 300
dz <- data.frame(x = runif(n, 1, 21), z = runif(n, -8.5, 8.5))
smz <- smoothCon(s(x, by = z, bs = "cr", k = 6), dz, knots = list(x = sz_knots), absorb.cons = TRUE)[[1]]
put("smoothcon_cr_by_numeric", list(x = dz$x, by = dz$z, knots = sz_knots, label = smz$label, X = smz$X,
                                    S = smz$S[[1]], C_rows = nrow(smz$C), rank = smz$rank, bs_dim = smz$bs.dim))
set.seed(14); n <- 1500
d14 <- data.frame(x = runif(n, 1, 21), z = runif(n, -8.5, 8.5), n = sample(20:200, n, TRUE))
d14$p <- rbinom(n, d14$n, 1 - exp(-exp(-4 + 0.08 * (d14$x - 10) - 0.012 * d14$z +
                                       0.004 * d14$z * sin(d14$x / 3)))) / d14$n
f14 <- "p ~ s(x, bs='cr', k=6) + s(x, by=z, bs='cr', k=6)"
m14 <- gam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14,
           knots = list(x = sz_knots), method = "REML")
# mgcv's default newton stops short of its own REML optimum on this fixture (the by smooth's sp is on a flat ridge),
# so the fit is repeated at a tight newton conv.tol. The tight fit is the reference for quantities at estimated sp
# only where its REML score is not higher than the default fit's (docs/PRIORITIES.md).
m14t <- gam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14,
            knots = list(x = sz_knots), method = "REML", control = gam.control(newton = list(conv.tol = 1e-12)))
put("gam_binomial_cloglog_by_numeric_reml", c(gam_case(m14, d14, f14, "binomial(link='cloglog')"),
                                              list(knots = list(x = sz_knots),
                                                   tight = c(gam_case(m14t, d14, f14, "binomial(link='cloglog')")[
                                                     c("sp", "edf", "eta", "se", "reml", "outer_iter", "outer_conv")],
                                                     list(conv_tol = 1e-12)))))
m14s <- gam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14,
            knots = list(x = sz_knots), method = "REML", select = TRUE)
put("gam_binomial_cloglog_by_numeric_select_reml", c(gam_case(m14s, d14, f14, "binomial(link='cloglog')"),
                                                     list(knots = list(x = sz_knots), select = TRUE)))

# 11. select = TRUE on section 8's rank-deficient shapes (8a: f + s(x) + s(f, x, sz); 8b: f with two sz smooths of a
# two-level factor). The null-space penalties (smoothCon's null.space.penalty, smooth.r) penalise the directions
# the factor shares with its sz smooths, so mgcv's fit is full rank (m$rank equals the coefficient count) and the
# per-term edf are identified.
m11a <- gam(as.formula(f8a), family = binomial(link = "cloglog"), weights = n, data = d10,
            knots = list(x = sz_knots), method = "REML", select = TRUE)
put("gam_binomial_cloglog_f_sz_select_reml", c(rank_case(m11a, d10, f8a, list(x = sz_knots)), list(select = TRUE)))
m11b <- gam(as.formula(f8b), family = binomial(link = "cloglog"), weights = n, data = d11,
            knots = list(x = sz_knots, z = sz_knots), method = "REML", select = TRUE)
put("gam_binomial_cloglog_two_sz_select_reml", c(rank_case(m11b, d11, f8b, list(x = sz_knots, z = sz_knots)),
                                                 list(select = TRUE)))

# 12. bam(method = "fREML", discrete = TRUE) (bgam.fitd and discrete.mf, bam.r), the exit test's fitter, on section 5's
# cr + ti model (12a) and section 7's sz model (12b, knots shared). discrete.mf bins each smooth's (or ti margin's)
# covariates with compress.df, so mgcv's discrete fit sits ~1e-3 from its own exact fit; bam at discrete = FALSE is
# recorded beside it ("exact") so a difference can be placed on the binning or on the iteration.
# record76 (written by section 76a): at 60 rows, predicted as new data so that nothing is snapped to a grid, the se from
# Vp and from Vc. predict.bam and predict.bamd remove the object's Vc and swallow unconditional = TRUE, so the se is
# the quadratic form in the model matrix, which is what predict.gam gives when it is called on the bam object itself.
record76 <- function(b, d) {
  rows <- unique(round(seq(1, nrow(d), length.out = 60)))
  X <- unname(predict(b, newdata = d[rows, , drop = FALSE], type = "lpmatrix")); Vc <- vcov(b, unconditional = TRUE)
  se <- sqrt(rowSums((X %*% Vc) * X))
  direct <- mgcv::predict.gam(b, newdata = d[rows, , drop = FALSE], se.fit = TRUE, unconditional = TRUE)$se.fit
  stopifnot(isTRUE(all.equal(se, as.numeric(direct), tolerance = 1e-8)))
  list(rows = rows, se = sqrt(rowSums((X %*% vcov(b)) * X)), se_unconditional = se)
}
bam_disc_case <- function(b, d, formula, family, extra = list()) {
  last76 <<- record76(b, d)
  c(list(data = d, formula = formula, family = family, method = "fREML", discrete = TRUE, sp = unname(b$sp),
         sp_labels = names(b$sp), labels = sapply(b$smooth, function(s) s$label),
         edf = sapply(b$smooth, function(sm) sum(b$edf[sm$first.para:sm$last.para])), edf_total = sum(b$edf),
         n_coef = length(coef(b)), eta = as.numeric(b$linear.predictors),
         se = as.numeric(predict(b, se.fit = TRUE)$se.fit), iter = b$iter), extra)
}
bam_exact <- function(b) list(sp = unname(b$sp), edf = sapply(b$smooth, function(sm) sum(b$edf[sm$first.para:sm$last.para])),
                              eta = as.numeric(b$linear.predictors), se = as.numeric(predict(b, se.fit = TRUE)$se.fit))
b12a <- bam(as.formula(f7), family = binomial(link = "cloglog"), weights = n, data = d7, method = "fREML", discrete = TRUE)
b12ae <- bam(as.formula(f7), family = binomial(link = "cloglog"), weights = n, data = d7, method = "fREML")
put("bam_discrete_binomial_cloglog_ti", bam_disc_case(b12a, d7, f7, "binomial(link='cloglog')",
                                                       list(exact = bam_exact(b12ae))))
b12b <- bam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
            method = "fREML", discrete = TRUE)
b12be <- bam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
             method = "fREML")
put("bam_discrete_binomial_cloglog_sz", bam_disc_case(b12b, d10, f10, "binomial(link='cloglog')",
                                                       list(knots = list(x = sz_knots), exact = bam_exact(b12be))))

# 12c, 12d: 12a and 12b with select = TRUE, as the exit test fits.
b12c <- bam(as.formula(f7), family = binomial(link = "cloglog"), weights = n, data = d7, method = "fREML", discrete = TRUE,
            select = TRUE)
b12ce <- bam(as.formula(f7), family = binomial(link = "cloglog"), weights = n, data = d7, method = "fREML", select = TRUE)
put("bam_discrete_binomial_cloglog_ti_select", bam_disc_case(b12c, d7, f7, "binomial(link='cloglog')",
                                                              list(select = TRUE, exact = bam_exact(b12ce))))
b12d <- bam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
            method = "fREML", discrete = TRUE, select = TRUE)
b12de <- bam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
             method = "fREML", select = TRUE)
put("bam_discrete_binomial_cloglog_sz_select", bam_disc_case(b12d, d10, f10, "binomial(link='cloglog')",
                                                              list(knots = list(x = sz_knots), select = TRUE,
                                                                   exact = bam_exact(b12de))))
# 12e: section 10's numeric-by model (f14 on d14, knots shared): discrete.mf compresses the by variable on its own,
# before the margin.
b12e <- bam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14, knots = list(x = sz_knots),
            method = "fREML", discrete = TRUE)
b12ee <- bam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14, knots = list(x = sz_knots),
             method = "fREML")
put("bam_discrete_binomial_cloglog_by_numeric", bam_disc_case(b12e, d14, f14, "binomial(link='cloglog')",
                                                               list(knots = list(x = sz_knots), exact = bam_exact(b12ee))))
# 13. bam(method = "fREML", discrete = TRUE, select = TRUE) on the exit formula's remaining shapes: 13a section 11a's
# factor main effect beside its sz smooth (f8a on d10), 13b section 10's numeric by (f14 on d14). mgcv's rank and the
# parametric edf are exported as in section 8, so a rank-deficient fit would show.
bam_rank <- function(b) {
  list(rank = b$rank, coef_names = names(coef(b)), param_labels = attr(b$pterms, "term.labels"),
       edf_param = unname(sapply(split(b$edf[seq_len(b$nsdf)], b$assign), sum)[-1]))
}
b13a <- bam(as.formula(f8a), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
            method = "fREML", discrete = TRUE, select = TRUE)
b13ae <- bam(as.formula(f8a), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
             method = "fREML", select = TRUE)
put("bam_discrete_binomial_cloglog_f_sz_select", bam_disc_case(b13a, d10, f8a, "binomial(link='cloglog')",
                                                                c(list(knots = list(x = sz_knots), select = TRUE,
                                                                       exact = bam_exact(b13ae)), bam_rank(b13a))))
b13b <- bam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14, knots = list(x = sz_knots),
            method = "fREML", discrete = TRUE, select = TRUE)
b13be <- bam(as.formula(f14), family = binomial(link = "cloglog"), weights = n, data = d14, knots = list(x = sz_knots),
             method = "fREML", select = TRUE)
put("bam_discrete_binomial_cloglog_by_numeric_select", bam_disc_case(b13b, d14, f14, "binomial(link='cloglog')",
                                                                      list(knots = list(x = sz_knots), select = TRUE,
                                                                           exact = bam_exact(b13be))))
# 14. the exit formula itself: section 3's b (bam(discrete = TRUE, select = TRUE), my_knots), every key result. Two factors
# with sz smooths of two covariates each, their interaction, a ti and a numeric by together. The response is written
# as a column p = DthCnt / ExposCnt (prior weights ExposCnt), so the exported formula needs no arithmetic on the left.
# mgcv's bam at discrete = FALSE is recorded beside it, and its rank and parametric edf as in section 13.
f$p <- f$DthCnt / f$ExposCnt
f14x <- paste('p ~ FaceSize + Smoke + FaceSize:Smoke + s(AttdAge, k=13, bs="cr") + s(PolYear, k=6, bs="cr") +',
              'ti(AttdAge, PolYear, k=c(13, 6), bs="cr") + s(FaceSize, AttdAge, bs="sz", k=13, xt=list(bs="cr")) +',
              's(Smoke, AttdAge, bs="sz", k=13, xt=list(bs="cr")) + s(FaceSize, PolYear, bs="sz", k=6, xt=list(bs="cr")) +',
              's(Smoke, PolYear, bs="sz", k=6, xt=list(bs="cr")) + s(AttdAge, by=StudyYear_C, k=13, bs="cr")')
b14 <- bam(as.formula(f14x), family = binomial(link = "cloglog"), weights = ExposCnt, data = f, knots = my_knots,
           method = "fREML", discrete = TRUE, select = TRUE)
stopifnot(isTRUE(all.equal(unname(b14$linear.predictors), unname(b$linear.predictors))))
b14e <- bam(as.formula(f14x), family = binomial(link = "cloglog"), weights = ExposCnt, data = f, knots = my_knots,
            method = "fREML", select = TRUE)
put("bam_discrete_exit_formula", bam_disc_case(b14, f, f14x, "binomial(link='cloglog')",
                                               c(list(knots = my_knots, weights = "ExposCnt", select = TRUE,
                                                      exact = bam_exact(b14e)), bam_rank(b14))))
# 15. predict.bam on new data from section 14's discrete fit b14 (predict.bamd, bam.r): discrete.mf re-runs on newdata,
# so each smooth covariate of newdata is compressed on its own (compress.df, m = 1000) over newdata's own range.
# 15a: 1500 rows with more than 1000 unique values per numeric covariate, so they are binned; 15b: 40 rows, not binned.
# mgcv's prediction at the raw covariates (discrete = FALSE, predict.gam) is recorded beside each, to show the
# binning moves eta by more than its gate on 15a.
set.seed(15)
nd_frame <- function(n) data.frame(AttdAge = runif(n, 5, 90), PolYear = runif(n, 1.5, 20), StudyYear_C = runif(n, -8, 8),
                                   FaceSize = factor(sample(c("Low", "High"), n, TRUE), levels = c("Low", "High")),
                                   Smoke = factor(sample(c("NS", "S"), n, TRUE), levels = c("NS", "S")))
for (case in list(list(name = "a", n = 1500), list(name = "b", n = 40))) {
  nd <- nd_frame(case$n)
  pr <- predict(b14, newdata = nd, se.fit = TRUE)
  pe <- predict(b14, newdata = nd, se.fit = TRUE, discrete = FALSE)
  put(paste0("bam_discrete_exit_predict_", case$name),
      list(newdata = nd, eta = as.numeric(pr$fit), se = as.numeric(pr$se.fit),
           eta_exact = as.numeric(pe$fit), se_exact = as.numeric(pe$se.fit)))
}
# 16. summary.gam of section 14's discrete fit b14 (summary.gam, mgcv.r; bam fits use it): the parametric table
# (estimate, se, z, p; the scale is fixed) and the smooth table (edf, Ref.df, Chi.sq, p), with the scalars printed
# beside them. Ref.df, Chi.sq and p come from testStat / reTest (mgcv.r). The factor levels are exported: the frame's
# levels (Low, High) are not the order R would sort the strings in, and the coefficient names depend on them.
s14 <- summary(b14)
put("bam_discrete_exit_summary", list(
  p_names = rownames(s14$p.table), p_table = unname(s14$p.table), p_columns = colnames(s14$p.table),
  s_names = rownames(s14$s.table), s_table = unname(s14$s.table), s_columns = colnames(s14$s.table),
  residual_df = s14$residual.df, n = s14$n, dev_expl = s14$dev.expl, r_sq = s14$r.sq, scale = s14$scale,
  null_space_dim = sapply(b14$smooth, function(sm) sm$null.space.dim), levels = lapply(f[sapply(f, is.factor)], levels)))
# 17. the rows bam(discrete = TRUE) takes each sum-to-zero constraint over (discrete.mf, bam.r; smoothCon, smooth.r).
# discrete.mf, under temp.seed(8547), compresses and shuffles each covariate (compress.df) and pads every column to the
# longest with sample(); gam.setup then builds the smooths on that padded frame, so colMeans(X) is over its rows.
# 17a: R's own stream under set.seed(8547) (RNG.c, random.c), the draws discrete.mf makes. 17b: section 14's padded
# frame (captured from the gam.setup call by trace) and the unit constraint direction (qr.Q of the stored qrc) of
# s(AttdAge), s(PolYear) and both ti margins.
set.seed(8547); r_unif <- runif(5); r_perm <- sample.int(981, 981); r_rep <- sample.int(985, 50, replace = TRUE)
set.seed(8547); r_mixed <- c(sample.int(2, 2), sample.int(70000, 5, replace = TRUE), sample.int(1, 3, replace = TRUE))
put("r_rng_set_seed_8547", list(seed = 8547, unif = r_unif, perm_981 = r_perm, rep_985_50 = r_rep,
                                mixed = list(perm_2 = r_mixed[1:2], rep_70000_5 = r_mixed[3:7], rep_1_3 = r_mixed[8:10])))
mf17 <- NULL
trace(mgcv:::gam.setup, quote(assign("mf17", data, envir = globalenv())), print = FALSE, where = asNamespace("mgcv"))
b17 <- bam(as.formula(f14x), family = binomial(link = "cloglog"), weights = ExposCnt, data = f, knots = my_knots,
           method = "fREML", discrete = TRUE, select = TRUE)
untrace(mgcv:::gam.setup, where = asNamespace("mgcv"))
stopifnot(isTRUE(all.equal(unname(b17$linear.predictors), unname(b14$linear.predictors))))
con_dir <- function(sm) as.numeric(qr.Q(attr(sm, "qrc"))[, 1])
ti17 <- b17$smooth[[which(sapply(b17$smooth, function(sm) sm$label) == "ti(PolYear,AttdAge)")]]
put("bam_discrete_constraint_rows", list(
  columns = names(mf17), maxr = nrow(mf17),
  AttdAge = mf17$AttdAge, PolYear = mf17$PolYear, StudyYear_C = mf17$StudyYear_C, p = mf17$p,
  weights = mf17[["(weights)"]], FaceSize = as.integer(mf17$FaceSize) - 1L, Smoke = as.integer(mf17$Smoke) - 1L,
  n_unique = sapply(mf17, function(v) length(unique(v))),
  constraint = list(s_AttdAge = con_dir(b17$smooth[[1]]), s_PolYear = con_dir(b17$smooth[[2]]),
                    ti_PolYear = con_dir(ti17$margin[[1]]), ti_AttdAge = con_dir(ti17$margin[[2]])),
  margin_terms = sapply(ti17$margin, function(m) m$term)))
# 18. mroot (mgcv.r, method = "chol": chol(A, pivot = TRUE, tol = 0), LAPACK dpstrf), the square root reTest takes of
# Ve[m, m] and recov of the total penalty (summary.gam's smooth-term tests, section 16's s_table). Two cases: a full-rank
# positive definite 5 x 5 and a 4 x 4 with exact zero pivots (rank 2).
set.seed(18); M18 <- matrix(rnorm(25), 5, 5); A18a <- crossprod(M18) + diag(5) * 0.1
A18b <- matrix(c(4, 0, 2, 0,  0, 0, 0, 0,  2, 0, 5, 0,  0, 0, 0, 0), 4, 4)
put("mroot_chol", list(cases = lapply(list(full = A18a, deficient = A18b), function(A) {
  B <- mroot(A); list(A = A, B = B, rank = ncol(B))
})))
# 19. psum.chisq (mgcv.r) and Davies' algorithm (davies.c), the distribution summary.gam's smooth-term p-values come from
# (reTest: psum.chisq(stat, ev), or psum.chisq(0, c(ev, -stat/k), df = c(rep(1, length(ev)), k)) for an estimated scale).
# Each case records p, and davies' trace and ifault (trace = TRUE), so the port is held to mgcv's path as well as its
# value. The cases reach: both range exits (far_tail, zero_q), the convergence factor (multi_q, far_tail, skew), the
# auxiliary integration (dominant), ties in |lb| (ties), non-central terms with a normal term, df rounding, and the
# liu2 fallback (nlim = 5: ifault 1). liu2 is also recorded on its own.
set.seed(19)
psum19 <- list(
  central = list(q = 12, lb = c(3.1, 1.7, 0.9, 0.4, 0.05)),
  multi_q_a = list(q = 0.5, lb = c(2, 1, 0.5)), multi_q_b = list(q = 5, lb = c(2, 1, 0.5)),
  multi_q_c = list(q = 20, lb = c(2, 1, 0.5)), multi_q_d = list(q = 60, lb = c(2, 1, 0.5)),
  far_tail = list(q = 500, lb = c(2, 1, 0.5)), zero_q = list(q = 0, lb = c(2, 1, 0.5)),
  scale_est = list(q = 0, lb = c(2.5, 1.2, 0.3, -9.4 / 40), df = c(1, 1, 1, 40)),
  noncentral = list(q = 15, lb = c(1.5, -0.7, 2), df = c(2, 3, 1), nc = c(0.5, 1, 2), sigz = 0.8),
  ties = list(q = 1.5, lb = c(1, -1, 1, -1, 0.5)),
  dominant = list(q = 3, lb = c(10, rep(0.01, 30))),
  many_small = list(q = 1.2, lb = c(1, runif(40, 0, 0.02))),
  skew = list(q = 25, lb = c(1, 0.999, 1e-3), df = c(1, 1, 50)),
  df_round = list(q = 9, lb = c(1.2, 0.6), df = c(2.5, 3.4)),
  fallback = list(q = 12, lb = c(3.1, 1.7, 0.9), nlim = 5),
  # davies.c branches reached only here (PR #25 review): the auxiliary loop's `ntm > lim` exit, which
  # returns c = -1 with ifault = 0 so psum.chisq reports p = 2 without a warning; cfe's `fail` return;
  # cfe's `axl = axl2` clamp
  aux_lim = list(q = 3, lb = c(10, rep(0.01, 30)), nlim = 5),
  cfe_fail = list(q = 3, lb = c(10, rep(0.5, 200))),
  cfe_clamp = list(q = 12, lb = c(1, 0.05)),
  # a negative nc: davies.c's ifault = 3 exit; psum.chisq's fallback needs nc = 0, so p = NA
  negative_nc = list(q = 4, lb = c(2, 1), nc = c(-1, 0)))
put("psum_chisq_davies", list(
  cases = lapply(psum19, function(a) {
    a$df <- if (is.null(a$df)) rep(1, length(a$lb)) else a$df
    a$nc <- if (is.null(a$nc)) rep(0, length(a$lb)) else a$nc
    a$sigz <- if (is.null(a$sigz)) 0 else a$sigz
    a$nlim <- if (is.null(a$nlim)) 100000 else a$nlim
    p <- suppressWarnings(psum.chisq(a$q, a$lb, df = a$df, nc = a$nc, sigz = a$sigz, nlim = a$nlim, trace = TRUE))
    c(lapply(a, I), list(p = as.numeric(p), trace = attr(p, "trace"), ifault = attr(p, "ifault")))
  }),
  liu2 = list(x = c(-1, 0.5, 5, 30), lambda = c(2, 1, 0.5), h = c(1, 2, 1),
              p = mgcv:::liu2(c(-1, 0.5, 5, 30), c(2, 1, 0.5), h = c(1, 2, 1)))))
# 20. vcov.gam (mgcv.r) of section 14's discrete fit b14: Vp (the default), Ve (freq = TRUE), Vc (unconditional = TRUE;
# bgam.fitd's Sl.postproc sets it for a discrete fit), and a dispersion rescaling (dispersion * vc / sig2), under
# names(b14$edf) as dimnames.
put("bam_discrete_exit_vcov", list(
  names = rownames(vcov(b14)), sig2 = b14$sig2, vc_is_null = is.null(b14$Vc),
  Vp = unname(vcov(b14)), Ve = unname(vcov(b14, freq = TRUE)), Vc = unname(vcov(b14, unconditional = TRUE)),
  Vp_dispersion_2 = unname(vcov(b14, dispersion = 2)), Ve_dispersion_2 = unname(vcov(b14, freq = TRUE, dispersion = 2))))
# 20b. vcov.gam on a free-scale REML gam fit (gaussian): sig2 is estimated, so dispersion * Vp / sig2 is
# dispersion * (X'WX + S)^-1 whatever the scale estimator; the names cover a factor's treatment columns and a cr smooth.
set.seed(20); n20 <- 300
d20 <- data.frame(x = runif(n20), g = factor(sample(c("a", "b", "c"), n20, TRUE), levels = c("a", "b", "c")))
d20$y <- sin(2 * pi * d20$x) + c(a = 0, b = 0.4, c = -0.3)[as.character(d20$g)] + rnorm(n20, sd = 0.3)
m20 <- gam(y ~ g + s(x, bs = "cr", k = 10), data = d20, method = "REML")
put("gam_gaussian_vcov_reml", list(data = d20, formula = "y ~ g + s(x, bs='cr', k=10)", family = "gaussian",
  method = "REML", levels = list(g = levels(d20$g)), names = rownames(vcov(m20)), sig2 = m20$sig2,
  Vp = unname(vcov(m20)), Vp_dispersion_2 = unname(vcov(m20, dispersion = 2)),
  se = as.numeric(predict(m20, se.fit = TRUE)$se.fit)))
# 21. k.check (plots.r), gam.check's basis-dimension test, on section 14's discrete fit b14 under set.seed(21): per smooth
# k', edf, k-index and p-value. n = 4000 <= subsample, so no subsample is drawn; each 1-D or tensor term draws n.rep
# shuffles sample(1:nr, nr) in smooth order, terms with a factor (sz) get NA and draw nothing, and a by variable is
# dropped. residuals(b14) (deviance residuals, residuals.gam) are recorded beside it.
set.seed(21); kc21 <- k.check(b14)
put("bam_discrete_exit_k_check", list(seed = 21, n_rep = 400, subsample = 5000, names = rownames(kc21),
  columns = colnames(kc21), k_table = unname(kc21), residuals = as.numeric(residuals(b14)),
  # the n > subsample branch (sample(1:n, subsample) before the loop), reached at subsample = 1000
  subsampled = list(subsample = 1000, n_rep = 50, k_table = unname({set.seed(21); k.check(b14, subsample = 1000, n.rep = 50)}))))
# 22. gam.check (plots.r) on section 14's discrete fit b14, without the plots (drawn to a null device): what it prints
# for a bam fit, whose optimizer is c("perf", "chol") so outer.info (Sl.fitChol's grad and hess at the last
# smoothing-parameter update) is printed as a list; then "Model rank = b$rank / length(coef)" and k.check at
# k.sample = 5000, k.rep = 200 under set.seed(22). qq.gam (rep = 0) draws s.rep = 10 permutations sample(U, n) before
# k.check runs, so gam.check's k table is not k.check's after the same seed: the table gam.check computes is taken
# from inside it with trace().
pdf(NULL)
trace(k.check, exit = quote(assign("kc22", returnValue(), envir = globalenv())), print = FALSE,
      where = asNamespace("mgcv"))
set.seed(22); gc22 <- capture.output(gam.check(b14))
untrace(k.check, where = asNamespace("mgcv")); invisible(dev.off())
put("bam_discrete_exit_gam_check", list(seed = 22, k_sample = 5000, k_rep = 200, method = b14$method,
  optimizer = b14$optimizer, grad = as.numeric(b14$outer.info$grad), hess = unname(b14$outer.info$hess),
  rank = b14$rank, n_coef = length(b14$coefficients), names = rownames(kc22), k_table = unname(kc22), output = gc22))
# 23. a factor by on a cr smooth (smoothCon, smooth.r): one copy of the smooth per level of f, each X multiplied by
# that level's dummy and labelled s(x):f<level>. The sum-to-zero constraint is kept and taken on the whole,
# un-multiplied X (before the by branch), so every copy has k - 1 coefficients. 23a: smoothCon's absorbed X and S
# per level at supplied knots; 23b: a REML gam fit of f + s(x, by = f); 23c: the same with bam(discrete = TRUE);
# 23d: 23c with select = TRUE, with predict.bam on new data.
set.seed(23); n <- 1500
d23 <- data.frame(x = runif(n, 1, 21), f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c")),
                  n = sample(20:200, n, TRUE))
d23$p <- rbinom(n, d23$n, 1 - exp(-exp(-4 + 0.08 * (d23$x - 10) + c(0, 0.3, -0.2)[as.integer(d23$f)] +
                                       c(0.2, -0.1, 0.4)[as.integer(d23$f)] * sin(d23$x / 3)))) / d23$n
sm23 <- smoothCon(s(x, by = f, bs = "cr", k = 6), d23, knots = list(x = sz_knots), absorb.cons = TRUE)
put("smoothcon_cr_by_factor", list(x = d23$x, group = as.integer(d23$f) - 1L, knots = sz_knots,
  labels = sapply(sm23, function(s) s$label), by_levels = sapply(sm23, function(s) s$by.level),
  X = lapply(sm23, function(s) s$X), S = lapply(sm23, function(s) s$S[[1]]), rank = sapply(sm23, function(s) s$rank)))
f23 <- "p ~ f + s(x, by=f, bs='cr', k=6)"
m23 <- gam(as.formula(f23), family = binomial(link = "cloglog"), weights = n, data = d23,
           knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_by_factor_reml", c(gam_case(m23, d23, f23, "binomial(link='cloglog')"),
  list(knots = list(x = sz_knots), rank = m23$rank, coef_names = names(coef(m23)))))
b23 <- bam(as.formula(f23), family = binomial(link = "cloglog"), weights = n, data = d23, knots = list(x = sz_knots),
           method = "fREML", discrete = TRUE)
put("bam_discrete_binomial_cloglog_by_factor", bam_disc_case(b23, d23, f23, "binomial(link='cloglog')",
  c(list(knots = list(x = sz_knots)), bam_rank(b23))))
b23s <- bam(as.formula(f23), family = binomial(link = "cloglog"), weights = n, data = d23, knots = list(x = sz_knots),
            method = "fREML", discrete = TRUE, select = TRUE)
set.seed(230); nd23 <- data.frame(x = runif(200, 1, 21),
                                  f = factor(sample(c("a", "b", "c"), 200, TRUE), levels = c("a", "b", "c")))
pr23 <- predict(b23s, nd23, se.fit = TRUE)
put("bam_discrete_binomial_cloglog_by_factor_select", bam_disc_case(b23s, d23, f23, "binomial(link='cloglog')",
  c(list(knots = list(x = sz_knots), select = TRUE, newdata = nd23, fit_new = as.numeric(pr23$fit),
         se_new = as.numeric(pr23$se.fit)), bam_rank(b23s))))
# 24. the fs factor-smooth interaction on a cr base (smooth.construct.fs.smooth.spec and nat.param, smooth.r): the base
# smooth re-parameterised by nat.param(type = 1), one uncentred copy per level, a range penalty and one penalty per
# null-space direction, each scaled by smoothCon. 24a: smoothCon's X, S list, rank and P at supplied knots, and
# PredictMat at new covariate values (Predict.matrix.fs.interaction), including values outside the knot range.
set.seed(24); n <- 400
d24 <- data.frame(x = runif(n, 1, 21), f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c")))
sm24 <- smoothCon(s(x, f, bs = "fs", xt = "cr", k = 6), d24, knots = list(x = sz_knots))[[1]]
nd24 <- data.frame(x = c(0.5, runif(30, 1, 21), 22), f = factor(sample(c("a", "b", "c"), 32, TRUE), levels = c("a", "b", "c")))
put("smoothcon_fs_cr", list(x = d24$x, group = as.integer(d24$f) - 1L, n_levels = 3L, knots = sz_knots, label = sm24$label,
  X = sm24$X, S = sm24$S, rank = sm24$rank, P = sm24$P, C_rows = nrow(sm24$C), null_space_dim = sm24$null.space.dim,
  new_x = nd24$x, new_group = as.integer(nd24$f) - 1L, X_new = PredictMat(sm24, nd24)))
# 24b. a REML gam fit with the fs term (no factor main effect, as mgcv's fs examples write it): fs smooths are not
# centred and side.constrain is FALSE, so the intercept lies in the span of the per-level null-space columns and only
# the null-space penalties make the fit identifiable; mgcv's rank is the full column count. predict.gam on new data
# (Predict.matrix.fs.interaction) with se.
set.seed(241); n <- 1500
d24b <- data.frame(x = runif(n, 1, 21), f = factor(sample(c("a", "b", "c"), n, TRUE), levels = c("a", "b", "c")),
                   n = sample(20:200, n, TRUE))
d24b$p <- rbinom(n, d24b$n, 1 - exp(-exp(-4 + 0.08 * (d24b$x - 10) + c(0, 0.3, -0.2)[as.integer(d24b$f)] +
                                         c(0.2, -0.1, 0.4)[as.integer(d24b$f)] * sin(d24b$x / 3)))) / d24b$n
f24b <- "p ~ s(x, f, bs='fs', xt='cr', k=6)"
m24b <- gam(as.formula(f24b), family = binomial(link = "cloglog"), weights = n, data = d24b,
            knots = list(x = sz_knots), method = "REML")
set.seed(242); nd24b <- data.frame(x = c(0.5, runif(60, 1, 21), 22),
                                   f = factor(sample(c("a", "b", "c"), 62, TRUE), levels = c("a", "b", "c")))
pr24b <- predict(m24b, nd24b, se.fit = TRUE)
put("gam_binomial_cloglog_fs_reml", c(gam_case(m24b, d24b, f24b, "binomial(link='cloglog')"),
  list(knots = list(x = sz_knots), rank = m24b$rank, coef_names = names(coef(m24b)), newdata = nd24b,
       fit_new = as.numeric(pr24b$fit), se_new = as.numeric(pr24b$se.fit))))
# 24c. fs beside terms in the span of its null-space columns, on 24b's data, REML: (i) the global-plus-group-curves form
# s(x) + s(x, f, bs = "fs"), (ii) a factor main effect beside the fs term. side.constrain is FALSE for fs, so gam.side adds
# no constraint; only the penalties identify the fit. mgcv's rank is recorded.
f24c1 <- "p ~ s(x, bs='cr', k=6) + s(x, f, bs='fs', xt='cr', k=6)"
m24c1 <- gam(as.formula(f24c1), family = binomial(link = "cloglog"), weights = n, data = d24b,
             knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_cr_fs_reml", c(gam_case(m24c1, d24b, f24c1, "binomial(link='cloglog')"),
  list(knots = list(x = sz_knots), rank = m24c1$rank, coef_names = names(coef(m24c1)))))
f24c2 <- "p ~ f + s(x, f, bs='fs', xt='cr', k=6)"
m24c2 <- gam(as.formula(f24c2), family = binomial(link = "cloglog"), weights = n, data = d24b,
             knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_factor_fs_reml", c(gam_case(m24c2, d24b, f24c2, "binomial(link='cloglog')"),
  list(knots = list(x = sz_knots), rank = m24c2$rank, coef_names = names(coef(m24c2)))))
# 24d. fs in bam(method = "fREML", discrete = TRUE) on 24b's data. bam marks fs (tensor.possible) as a tensor.smooth.spec
# with one margin per written term, so discrete.mf compresses x and f in written order; gam.setup then builds the term on
# discrete.mf's padded frame mf0, so nat.param's P and smoothCon's penalty scaling are taken over mf0's rows, not the data.
# Both written orders (the padding draws differ), with P and S recorded, predict.bam on 24b's new data, and summary's
# s.table (fs has null.space.dim 0, so summary.gam takes reTest).
for (f24d in c("p ~ s(x, f, bs='fs', xt='cr', k=6)", "p ~ s(f, x, bs='fs', xt='cr', k=6)")) {
  b24d <- bam(as.formula(f24d), family = binomial(link = "cloglog"), weights = n, data = d24b,
              knots = list(x = sz_knots), method = "fREML", discrete = TRUE)
  pr24d <- predict(b24d, nd24b, se.fit = TRUE)
  put(if (grepl("s\\(x, f", f24d)) "bam_discrete_binomial_cloglog_fs" else "bam_discrete_binomial_cloglog_fs_factor_first",
      bam_disc_case(b24d, d24b, f24d, "binomial(link='cloglog')",
        c(list(knots = list(x = sz_knots), P = b24d$smooth[[1]]$P, S = b24d$smooth[[1]]$S, newdata = nd24b,
               fit_new = as.numeric(pr24d$fit), se_new = as.numeric(pr24d$se.fit),
               s_table = unname(summary(b24d)$s.table)), bam_rank(b24d))))
}
# 24e. select = TRUE with fs (smoothCon's null.space.penalty branch, smooth.r): fs has several penalties, so mgcv takes
# need.full, sums them and adds U U' only for eigenvalues below max * eps^0.66. The fs penalties sum to full rank, so the
# fs term gets no extra penalty and the fit equals the select = FALSE one (recorded as n_penalties and eta_vs_noselect).
# (i) 24b's REML fit, (ii) 24d's discrete bam in written order, (iii) 24c's s(x) + fs REML fit, where the cr smooth does
# get its null-space penalty.
m24e1 <- gam(as.formula(f24b), family = binomial(link = "cloglog"), weights = n, data = d24b,
             knots = list(x = sz_knots), method = "REML", select = TRUE)
put("gam_binomial_cloglog_fs_select_reml", c(gam_case(m24e1, d24b, f24b, "binomial(link='cloglog')"),
  list(knots = list(x = sz_knots), select = TRUE, rank = m24e1$rank, coef_names = names(coef(m24e1)),
       n_penalties = sapply(m24e1$smooth, function(s) length(s$S)),
       eta_vs_noselect = max(abs(m24e1$linear.predictors - m24b$linear.predictors)))))
f24e2 <- "p ~ s(x, f, bs='fs', xt='cr', k=6)"
b24e2 <- bam(as.formula(f24e2), family = binomial(link = "cloglog"), weights = n, data = d24b,
             knots = list(x = sz_knots), method = "fREML", discrete = TRUE, select = TRUE)
b24e2n <- bam(as.formula(f24e2), family = binomial(link = "cloglog"), weights = n, data = d24b,
              knots = list(x = sz_knots), method = "fREML", discrete = TRUE)
put("bam_discrete_binomial_cloglog_fs_select", bam_disc_case(b24e2, d24b, f24e2, "binomial(link='cloglog')",
  c(list(knots = list(x = sz_knots), select = TRUE, n_penalties = sapply(b24e2$smooth, function(s) length(s$S)),
         eta_vs_noselect = max(abs(b24e2$linear.predictors - b24e2n$linear.predictors))), bam_rank(b24e2))))
m24e3 <- gam(as.formula(f24c1), family = binomial(link = "cloglog"), weights = n, data = d24b,
             knots = list(x = sz_knots), method = "REML", select = TRUE)
put("gam_binomial_cloglog_cr_fs_select_reml", c(gam_case(m24e3, d24b, f24c1, "binomial(link='cloglog')"),
  list(knots = list(x = sz_knots), select = TRUE, rank = m24e3$rank, coef_names = names(coef(m24e3)),
       n_penalties = sapply(m24e3$smooth, function(s) length(s$S)))))
# 25. the re random-effect term (smooth.construct.re.smooth.spec, smooth.r): model.matrix(~ g - 1), one identity
# penalty, null.space.dim 0, not centred. On 24b's frame with an eight-level factor g whose level effects enter the
# response. (a) beside a cr smooth as a REML gam; (b) the same as bam(method = "fREML", discrete = TRUE), where bam marks
# re tensor.possible and discrete.mf compresses g as a one-variable margin; (c) and (d) beside the fs term, REML gam and
# discrete bam. predict on new data (Predict.matrix.random.effect) with se; rank and coefficient names recorded.
set.seed(251)
d25 <- d24b[, c("x", "f", "n")]
d25$g <- factor(sample(paste0("g", 1:8), n, TRUE), levels = paste0("g", 1:8))
ge25 <- rnorm(8, 0, 0.3)
d25$p <- rbinom(n, d25$n, 1 - exp(-exp(-4 + 0.08 * (d25$x - 10) + c(0, 0.3, -0.2)[as.integer(d25$f)] +
                                       c(0.2, -0.1, 0.4)[as.integer(d25$f)] * sin(d25$x / 3) +
                                       ge25[as.integer(d25$g)]))) / d25$n
nd25 <- nd24b
nd25$g <- factor(sample(paste0("g", 1:8), nrow(nd25), TRUE), levels = paste0("g", 1:8))
re_extra <- function(m) {
  pr <- predict(m, nd25, se.fit = TRUE)
  list(knots = list(x = sz_knots), rank = m$rank, coef_names = names(coef(m)), newdata = nd25,
       fit_new = as.numeric(pr$fit), se_new = as.numeric(pr$se.fit))
}
f25a <- "p ~ s(x, bs='cr', k=6) + s(g, bs='re')"
f25c <- "p ~ s(x, f, bs='fs', xt='cr', k=6) + s(g, bs='re')"
m25a <- gam(as.formula(f25a), family = binomial(link = "cloglog"), weights = n, data = d25,
            knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_cr_re_reml", c(gam_case(m25a, d25, f25a, "binomial(link='cloglog')"), re_extra(m25a)))
b25b <- bam(as.formula(f25a), family = binomial(link = "cloglog"), weights = n, data = d25,
            knots = list(x = sz_knots), method = "fREML", discrete = TRUE)
put("bam_discrete_binomial_cloglog_cr_re", bam_disc_case(b25b, d25, f25a, "binomial(link='cloglog')",
                                                         c(re_extra(b25b), list(rank = b25b$rank))))
m25c <- gam(as.formula(f25c), family = binomial(link = "cloglog"), weights = n, data = d25,
            knots = list(x = sz_knots), method = "REML")
put("gam_binomial_cloglog_fs_re_reml", c(gam_case(m25c, d25, f25c, "binomial(link='cloglog')"), re_extra(m25c)))
b25d <- bam(as.formula(f25c), family = binomial(link = "cloglog"), weights = n, data = d25,
            knots = list(x = sz_knots), method = "fREML", discrete = TRUE)
put("bam_discrete_binomial_cloglog_fs_re", bam_disc_case(b25d, d25, f25c, "binomial(link='cloglog')",
                                                         c(re_extra(b25d), list(rank = b25d$rank))))
# 26. the te tensor product smooth on cr margins (te, smooth.construct.tensor.smooth.spec, tensor.prod.model.matrix,
# tensor.prod.penalties and Predict.matrix.tensor.smooth, smooth.r). Unlike ti, te builds each margin with
# smooth.construct (no margin constraint, unscaled penalty); cr margins set noterp, so the np = TRUE
# re-parameterisation is skipped; each margin penalty is divided by its largest eigenvalue; smoothCon then scales
# the tensor penalties and absorbs one sum-to-zero constraint on the whole product. 26a: two margins, x at supplied
# knots and z at default knots; 26a3: three margins at default knots. X, S, rank, null.space.dim, the margin knots
# and PredictMat at new values (outside the knot range too).
set.seed(26); n <- 300
d26 <- data.frame(x = runif(n, 1, 21), z = rnorm(n), w = runif(n, -2, 5))
nd26 <- data.frame(x = c(0.5, runif(25, 1, 21), 22), z = c(min(d26$z) - 0.3, rnorm(25), max(d26$z) + 0.2),
                   w = c(-2.5, runif(25, -2, 5), 5.5))
te_case <- function(sm, vars) list(data = d26[vars], newdata = nd26[vars], label = sm$label,
  margin_knots = lapply(sm$margin, function(mg) mg$xp), X = sm$X, S = sm$S, rank = sm$rank,
  null_space_dim = sm$null.space.dim, n_cons = attr(sm, "nCons"), X_new = PredictMat(sm, nd26))
sm26 <- smoothCon(te(x, z, bs = "cr", k = c(5, 4)), d26, knots = list(x = c(1, 3, 7, 12, 21)), absorb.cons = TRUE)[[1]]
put("smoothcon_te_cr", te_case(sm26, c("x", "z")))
sm26c <- smoothCon(te(x, z, w, bs = "cr", k = c(4, 4, 3)), d26, absorb.cons = TRUE)[[1]]
put("smoothcon_te_cr_three", te_case(sm26c, c("x", "z", "w")))
# 26b. te on cr in a REML gam fit (binomial cloglog, weights n): (i) p ~ te(x, z, k=c(5, 4)) with x's knots supplied;
# (ii) a factor main effect beside te(x, z) at default knots (k = 5 per margin, te's default). gam.side has
# nothing to do in either (no other smooth shares x or z). predict.gam on new data (Predict.matrix.tensor.smooth)
# with se, mgcv's rank and coefficient names.
set.seed(262); n <- 1500
d26b <- data.frame(x = runif(n, 1, 21), z = rnorm(n), f = factor(sample(c("a", "b", "c"), n, TRUE),
                   levels = c("a", "b", "c")), n = sample(20:200, n, TRUE))
d26b$p <- rbinom(n, d26b$n, 1 - exp(-exp(-4 + 0.08 * (d26b$x - 10) + 0.3 * sin(d26b$z) * cos(d26b$x / 4) +
                                         c(0, 0.25, -0.15)[as.integer(d26b$f)]))) / d26b$n
set.seed(263); nd26b <- data.frame(x = c(0.5, runif(60, 1, 21), 22), z = c(-3.5, rnorm(60), 3.5),
                                   f = factor(sample(c("a", "b", "c"), 62, TRUE), levels = c("a", "b", "c")))
te_knots <- list(x = c(1, 3, 7, 12, 21))
te_extra <- function(m, kn) {
  pr <- predict(m, nd26b, se.fit = TRUE)
  list(knots = kn, rank = m$rank, coef_names = names(coef(m)), newdata = nd26b,
       fit_new = as.numeric(pr$fit), se_new = as.numeric(pr$se.fit))
}
f26b1 <- "p ~ te(x, z, bs='cr', k=c(5, 4))"
m26b1 <- gam(as.formula(f26b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "REML")
put("gam_binomial_cloglog_te_reml", c(gam_case(m26b1, d26b, f26b1, "binomial(link='cloglog')"),
                                      te_extra(m26b1, te_knots)))
f26b2 <- "p ~ f + te(x, z)"
m26b2 <- gam(as.formula(f26b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "REML")
put("gam_binomial_cloglog_factor_te_reml", c(gam_case(m26b2, d26b, f26b2, "binomial(link='cloglog')"),
                                             te_extra(m26b2, NULL)))
# 26c. 26b's two models as bam(method = "fREML", discrete = TRUE). bam marks te tensor.smooth.spec: tero puts the
# margin with the largest bs.dim last (k = c(5, 4) becomes te(z,x), k = c(4, 5)), discrete.mf compresses each margin
# covariate on its own, and gam.setup builds the term on the padded frame mf0, so the penalty scaling and the
# sum-to-zero constraint are taken over mf0's rows. predict.bamd on new data, mgcv's rank and coefficient names, and
# the te term's constraint direction (con_dir, section 17), which over the data rows instead misses.
te_disc_extra <- function(b, kn) {
  te_sm <- b$smooth[[which(sapply(b$smooth, function(sm) inherits(sm, "tensor.smooth")))]]
  c(te_extra(b, kn), list(constraint = con_dir(te_sm)))
}
b26c1 <- bam(as.formula(f26b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "fREML", discrete = TRUE)
put("bam_discrete_binomial_cloglog_te", bam_disc_case(b26c1, d26b, f26b1, "binomial(link='cloglog')",
                                                      te_disc_extra(b26c1, te_knots)))
b26c2 <- bam(as.formula(f26b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "fREML",
             discrete = TRUE)
put("bam_discrete_binomial_cloglog_factor_te", bam_disc_case(b26c2, d26b, f26b2, "binomial(link='cloglog')",
                                                             te_disc_extra(b26c2, NULL)))
# 26d. select = TRUE with te. smoothCon's null.space.penalty branch takes need.full for a multi-penalty term: St is the
# sum of the (scaled, constrained) penalties (S[[1]] counted twice, which leaves the null space unchanged), and U U' is
# appended for the eigenvectors with eigenvalue below max * eps^0.66, rank sum(ind), null.space.dim 0. For te on two
# cr margins the null space of the sum is 2 x 2 less the constraint: three. 26d1: smoothCon on section 26's data with
# null.space.penalty = TRUE (the S list and rank). Then 26b's two models with select = TRUE as a REML gam (26d2, 26d3)
# and as a discrete bam (26d4, 26d5), each with predict on new data.
sm26d <- smoothCon(te(x, z, bs = "cr", k = c(5, 4)), d26, knots = list(x = c(1, 3, 7, 12, 21)), absorb.cons = TRUE,
                   null.space.penalty = TRUE)[[1]]
put("smoothcon_te_cr_select", te_case(sm26d, c("x", "z")))
m26d2 <- gam(as.formula(f26b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "REML", select = TRUE)
put("gam_binomial_cloglog_te_select_reml", c(gam_case(m26d2, d26b, f26b1, "binomial(link='cloglog')"),
                                             te_extra(m26d2, te_knots), list(select = TRUE)))
m26d3 <- gam(as.formula(f26b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "REML",
             select = TRUE)
put("gam_binomial_cloglog_factor_te_select_reml", c(gam_case(m26d3, d26b, f26b2, "binomial(link='cloglog')"),
                                                    te_extra(m26d3, NULL), list(select = TRUE)))
b26d4 <- bam(as.formula(f26b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "fREML", discrete = TRUE, select = TRUE)
put("bam_discrete_binomial_cloglog_te_select", bam_disc_case(b26d4, d26b, f26b1, "binomial(link='cloglog')",
                                                             c(te_disc_extra(b26d4, te_knots), list(select = TRUE))))
b26d5 <- bam(as.formula(f26b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "fREML",
             discrete = TRUE, select = TRUE)
put("bam_discrete_binomial_cloglog_factor_te_select",
    bam_disc_case(b26d5, d26b, f26b2, "binomial(link='cloglog')", c(te_disc_extra(b26d5, NULL), list(select = TRUE))))
# 27. the t2 tensor product smooth on cr margins, the basis (t2, smooth.construct.t2.smooth.spec, t2.model.matrix and
# Predict.matrix.t2.smooth, smooth.r). Each margin is built by smooth.construct (unconstrained, unscaled cr penalty) and
# re-parameterised by nat.param(type = 3, unit.fnorm = TRUE): penalty the identity on its range columns, the null space
# rotated so that the constant is its last column. t2.model.matrix forms the row products of range ("r") and null
# ("n") parts, one identity penalty per penalised block (names(S) is p.lab); full = FALSE. The fit constraint C sums the
# unpenalised (all-null) block only; smoothCon absorbs it by its sparse branch (indi, the nonzero columns), so the
# range columns are untouched. Cp = colSums(X) is the prediction constraint: smoothCon keeps Xp and Sp under it, and
# PredictMat uses it (attr qrc). 27a: two margins on section 26's data, x at supplied knots; 27a3: three margins at
# default knots. Before absorption (absorb.cons = FALSE) too: X, S, C and Cp.
t2_case <- function(sm, raw, vars) list(data = d26[vars], newdata = nd26[vars], label = sm$label,
  margin_knots = lapply(sm$margin, function(mg) mg$xp), margin_P = raw$P, p_lab = names(raw$S),
  X_raw = raw$X, S_raw = raw$S, C_raw = raw$C, Cp_raw = raw$Cp, rank_raw = raw$rank,
  null_space_dim_raw = raw$null.space.dim, X = sm$X, S = unname(sm$S), Xp = sm$Xp, Sp = unname(sm$Sp),
  rank = sm$rank, null_space_dim = sm$null.space.dim, n_cons = attr(sm, "nCons"), indi = attr(sm, "indi"),
  X_new = PredictMat(sm, nd26))
t2_kn <- list(x = c(1, 3, 7, 12, 21))
sm27 <- smoothCon(t2(x, z, bs = "cr", k = c(5, 4)), d26, knots = t2_kn, absorb.cons = TRUE)[[1]]
raw27 <- smoothCon(t2(x, z, bs = "cr", k = c(5, 4)), d26, knots = t2_kn, absorb.cons = FALSE)[[1]]
put("smoothcon_t2_cr", t2_case(sm27, raw27, c("x", "z")))
sm27c <- smoothCon(t2(x, z, w, bs = "cr", k = c(4, 4, 3)), d26, absorb.cons = TRUE)[[1]]
raw27c <- smoothCon(t2(x, z, w, bs = "cr", k = c(4, 4, 3)), d26, absorb.cons = FALSE)[[1]]
put("smoothcon_t2_cr_three", t2_case(sm27c, raw27c, c("x", "z", "w")))
# 27b. t2 on cr in a REML gam fit, on section 26b's data and new data (binomial cloglog, weights n): (i) p ~ t2(x, z,
# k=c(5, 4)) with x's knots supplied; (ii) a factor main effect beside t2(x, z) at default knots. gam fits in smoothCon's
# fit parameterisation (X, constraint C) and estimate.gam then maps coefficients, Vp and Ve to the prediction one (Xp,
# constraint Cp) with gam.setup's G$P; edf, eta and se come from before that map, and predict.gam uses Xp with the mapped
# coefficients. predict on new data with se, mgcv's rank and coefficient names.
f27b1 <- "p ~ t2(x, z, bs='cr', k=c(5, 4))"
m27b1 <- gam(as.formula(f27b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "REML")
put("gam_binomial_cloglog_t2_reml", c(gam_case(m27b1, d26b, f27b1, "binomial(link='cloglog')"),
                                      te_extra(m27b1, te_knots)))
f27b2 <- "p ~ f + t2(x, z)"
m27b2 <- gam(as.formula(f27b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "REML")
# mgcv's default newton stops short of its own REML optimum here: the rn block's sp (x's range by z's null space) is on
# a flat ridge towards infinity (log sp 5.45 by default, 19.4 at a tight conv.tol, with a lower REML score), and the two
# mgcv fits differ by 1.2e-3 on eta. The fit is repeated at a tight newton conv.tol, the reference for quantities at
# estimated sp where its REML score is not higher than the default fit's (docs/PRIORITIES.md).
m27b2t <- gam(as.formula(f27b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "REML",
              control = gam.control(newton = list(conv.tol = 1e-12)))
pr27b2t <- predict(m27b2t, nd26b, se.fit = TRUE)
put("gam_binomial_cloglog_factor_t2_reml", c(gam_case(m27b2, d26b, f27b2, "binomial(link='cloglog')"),
    te_extra(m27b2, NULL),
    list(tight = c(gam_case(m27b2t, d26b, f27b2, "binomial(link='cloglog')")[
      c("sp", "edf", "eta", "se", "reml", "outer_iter", "outer_conv")],
      list(conv_tol = 1e-12, fit_new = as.numeric(pr27b2t$fit), se_new = as.numeric(pr27b2t$se.fit))))))
# 27c. t2 on cr in bam(method = "fREML", discrete = TRUE). bam calls gam.setup(..., modCon = 2), so smoothCon sets the
# fit constraint to the prediction one (sm$C <- sm$Cp, colSums(X), dense: the full QR branch); fit and prediction
# parameterisations are then one and bam applies no G$P. A t2.smooth.spec is not a tensor.smooth.spec: tero leaves it
# alone and discrete.mf (nmarg = 1) compresses its covariates jointly, one compress.df call on (x, z) (uniquecombs orders
# multi-column rows by their text, paste0(x, "*", z), in the C locale). The term is built on the padded frame mf0.
# 27c1, 27c2: 27b's two models (every (x, z) pair unique, so compress.df returns the data unshuffled). 27c3: x on a
# 0.5 grid and z to one decimal, so pairs repeat: the unique pairs are shuffled and the columns padded. predict.bamd on
# new data, rank, coefficient names and the constraint direction (con_dir). 27c4: compress.df on two columns with
# repeated rows written in mixed notation, under set.seed(8547): the unique rows in mgcv's (shuffled) order.
t2_disc_extra <- function(b, kn, nd) {
  t2_sm <- b$smooth[[which(sapply(b$smooth, function(sm) inherits(sm, "t2.smooth")))]]
  pr <- predict(b, nd, se.fit = TRUE)
  list(knots = kn, rank = b$rank, coef_names = names(coef(b)), newdata = nd, fit_new = as.numeric(pr$fit),
       se_new = as.numeric(pr$se.fit), constraint = con_dir(t2_sm))
}
b27c1 <- bam(as.formula(f27b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "fREML", discrete = TRUE)
put("bam_discrete_binomial_cloglog_t2", bam_disc_case(b27c1, d26b, f27b1, "binomial(link='cloglog')",
                                                      t2_disc_extra(b27c1, te_knots, nd26b)))
b27c2 <- bam(as.formula(f27b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "fREML",
             discrete = TRUE)
put("bam_discrete_binomial_cloglog_factor_t2", bam_disc_case(b27c2, d26b, f27b2, "binomial(link='cloglog')",
                                                             t2_disc_extra(b27c2, NULL, nd26b)))
set.seed(273); n <- 2000
d27c <- data.frame(x = round(runif(n, 1, 21) * 2) / 2, z = round(rnorm(n), 1), n = sample(20:200, n, TRUE))
d27c$p <- rbinom(n, d27c$n, 1 - exp(-exp(-4 + 0.08 * (d27c$x - 10) + 0.3 * sin(d27c$z) * cos(d27c$x / 4)))) / d27c$n
nd27c <- data.frame(x = c(0.5, runif(40, 1, 21), 22), z = c(-3.5, rnorm(40), 3.5))
f27c3 <- "p ~ t2(x, z, bs='cr', k=c(6, 5))"
b27c3 <- bam(as.formula(f27c3), family = binomial(link = "cloglog"), weights = n, data = d27c, method = "fREML",
             discrete = TRUE)
put("bam_discrete_binomial_cloglog_t2_repeated", bam_disc_case(b27c3, d27c, f27c3, "binomial(link='cloglog')",
    c(t2_disc_extra(b27c3, NULL, nd27c), list(n_unique_pairs = nrow(unique(d27c[c("x", "z")]))))))
set.seed(274)
dj <- data.frame(x = sample(c(1, 2.5, 10, 0.75, 1e5, 1e-4, -3, 12, 100, 0.001), 400, TRUE),
                 z = sample(c(-1.5, 0.2, 7, 30, 1e-5, 123456), 400, TRUE))
set.seed(8547); xu <- mgcv:::compress.df(dj)
put("compress_df_joint_order", list(columns = as.list(dj), nr = nrow(xu), x = xu$x, z = xu$z,
                                    index = as.integer(attr(xu, "index")), text = paste0(dj$x, "*", dj$z)))
# 27c5. more than 100^2 unique (x, z) pairs, so compress.df's grid branch fires on the joint term: each column is snapped
# to 100 points over its range before uniquecombs' text order and the shuffle (PR #47 review). The fit, and compress.df's
# shuffled rows and index under set.seed(8547).
set.seed(275); n <- 12000
d27e <- data.frame(x = runif(n, 1, 21), z = rnorm(n), n = sample(20:200, n, TRUE))
d27e$p <- rbinom(n, d27e$n, 1 - exp(-exp(-4 + 0.08 * (d27e$x - 10) + 0.3 * sin(d27e$z) * cos(d27e$x / 4)))) / d27e$n
f27c5 <- "p ~ t2(x, z, bs='cr', k=c(5, 4))"
b27c5 <- bam(as.formula(f27c5), family = binomial(link = "cloglog"), weights = n, data = d27e, method = "fREML",
             discrete = TRUE)
set.seed(8547); xu27e <- mgcv:::compress.df(d27e[c("x", "z")])
put("bam_discrete_binomial_cloglog_t2_binned", bam_disc_case(b27c5, d27e, f27c5, "binomial(link='cloglog')",
    c(t2_disc_extra(b27c5, NULL, nd27c), list(compress_nr = nrow(xu27e), compress_x = xu27e$x, compress_z = xu27e$z,
                                              compress_index = as.integer(attr(xu27e, "index"))))))
# 27d. select = TRUE with t2. smoothCon's null.space.penalty branch takes need.full for t2 (several penalties): St is
# the sum of the scaled, constrained penalties and U U' is appended over its eigenvectors with eigenvalue below
# max * eps^0.66 (rank 3 here: the 2 x 2 all-null block less the constraint), null.space.dim 0. The penalty is built in
# the fit parameterisation, so under gam's sparse C (modCon = 0) and under bam's dense Cp (modCon = 2); smoothCon adds
# none to Sp. 27d1: smoothCon on section 27's data at both modCon. Then 27b's two models with select = TRUE as a REML gam
# (27d2, 27d3; 27d3's rn sp is again on its flat ridge, so it is refitted at a tight newton conv.tol as in 27b) and as a
# discrete bam (27d4, 27d5), each with predict on new data.
t2s_case <- function(sm) list(data = d26[c("x", "z")], X = sm$X, S = unname(sm$S), rank = sm$rank,
                              null_space_dim = sm$null.space.dim)
put("smoothcon_t2_cr_select", list(
  mod_con_0 = t2s_case(smoothCon(t2(x, z, bs = "cr", k = c(5, 4)), d26, knots = t2_kn, absorb.cons = TRUE,
                                 null.space.penalty = TRUE)[[1]]),
  mod_con_2 = t2s_case(smoothCon(t2(x, z, bs = "cr", k = c(5, 4)), d26, knots = t2_kn, absorb.cons = TRUE,
                                 null.space.penalty = TRUE, modCon = 2)[[1]])))
m27d2 <- gam(as.formula(f27b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "REML", select = TRUE)
put("gam_binomial_cloglog_t2_select_reml", c(gam_case(m27d2, d26b, f27b1, "binomial(link='cloglog')"),
                                             te_extra(m27d2, te_knots), list(select = TRUE)))
m27d3 <- gam(as.formula(f27b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "REML",
             select = TRUE)
m27d3t <- gam(as.formula(f27b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "REML",
              select = TRUE, control = gam.control(newton = list(conv.tol = 1e-12)))
pr27d3t <- predict(m27d3t, nd26b, se.fit = TRUE)
put("gam_binomial_cloglog_factor_t2_select_reml", c(gam_case(m27d3, d26b, f27b2, "binomial(link='cloglog')"),
    te_extra(m27d3, NULL), list(select = TRUE),
    list(tight = c(gam_case(m27d3t, d26b, f27b2, "binomial(link='cloglog')")[
      c("sp", "edf", "eta", "se", "reml", "outer_iter", "outer_conv")],
      list(conv_tol = 1e-12, fit_new = as.numeric(pr27d3t$fit), se_new = as.numeric(pr27d3t$se.fit))))))
b27d4 <- bam(as.formula(f27b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "fREML", discrete = TRUE, select = TRUE)
put("bam_discrete_binomial_cloglog_t2_select", bam_disc_case(b27d4, d26b, f27b1, "binomial(link='cloglog')",
    c(t2_disc_extra(b27d4, te_knots, nd26b), list(select = TRUE))))
b27d5 <- bam(as.formula(f27b2), family = binomial(link = "cloglog"), weights = n, data = d26b, method = "fREML",
             discrete = TRUE, select = TRUE)
put("bam_discrete_binomial_cloglog_factor_t2_select", bam_disc_case(b27d5, d26b, f27b2, "binomial(link='cloglog')",
    c(t2_disc_extra(b27d5, NULL, nd26b), list(select = TRUE))))
# 27e. mgcv's newton (gam.fit3.r) trajectory on REML gam fits whose stop depends on the search: the iteration count,
# the convergence message, the REML score after every iteration (outer.info$score.hist), the gradient at the stop and
# the log smoothing parameters. Data, formulas and default fits are in the named fixtures.
newton_case <- function(name, m) list(fixture = name, iter = m$outer.info$iter, conv = m$outer.info$conv,
                                      score_hist = m$outer.info$score.hist, grad = as.numeric(m$outer.info$grad),
                                      lsp = as.numeric(log(m$sp)))
put("gam_newton_trajectories", list(cases = list(
  newton_case("gam_binomial_cloglog_factor_t2_reml", m27b2),
  newton_case("gam_binomial_cloglog_factor_t2_select_reml", m27d3),
  newton_case("gam_binomial_cloglog_sz_select_reml", m10s),
  newton_case("gam_binomial_cloglog_cr_fs_select_reml", m24e3),
  newton_case("gam_binomial_cloglog_by_numeric_reml", m14))))
# 28. the thin-plate regression spline, one covariate (smooth.construct.tp.smooth.spec, smooth.r; construct_tprs, tprs.c),
# mgcv's default smooth. Fewer than max.knots = 2000 distinct values, so no subsampling. x is rounded to two decimals
# so values repeat (the basis is built on the unique values). 28a: smoothCon(s(x, bs = "tp", k = 8), absorb.cons = TRUE)
# on the data: X and S (compared up to the eigenvector gauge, tests/test_tp_fit.py). 28b: p ~ s(x) + s(z, bs = "cr",
# k = 6) as a REML gam (binomial cloglog, weights n), predict on new data with se, including x outside its range.
# 28c: two tp smooths at set k in a Poisson REML gam with an exposure offset. 28d: 28b with select = TRUE.
set.seed(28); n <- 1200
d28 <- data.frame(x = round(runif(n, 0, 10), 2), z = runif(n, -1, 1), n = sample(20:200, n, TRUE))
d28$p <- rbinom(n, d28$n, 1 - exp(-exp(-3.5 + 0.4 * sin(d28$x / 1.6) + 0.3 * d28$z^2))) / d28$n
nd28 <- data.frame(x = c(-0.5, 0, 2.345, 5, 7.77, 10, 10.5), z = c(0, -1, 0.3, 0.9, -0.4, 1, 0.2))
sc28 <- smoothCon(s(x, bs = "tp", k = 8), d28, absorb.cons = TRUE)[[1]]
put("smoothcon_tp_k8", list(x = d28$x, k = 8, X = sc28$X, S = sc28$S[[1]], null_space_dim = sc28$null.space.dim,
                            rank = sc28$rank))
f28b <- "p ~ s(x) + s(z, bs='cr', k=6)"
m28b <- gam(as.formula(f28b), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML")
pr28b <- predict(m28b, nd28, se.fit = TRUE)
put("gam_binomial_cloglog_tp_reml", c(gam_case(m28b, d28, f28b, "binomial(link='cloglog')"),
    list(rank = m28b$rank, coef_names = names(coef(m28b)), newdata = nd28,
         fit_new = as.numeric(pr28b$fit), se_new = as.numeric(pr28b$se.fit))))
d28$expo <- round(runif(n, 200, 5000)); d28$log_expo <- log(d28$expo)
d28$deaths <- rpois(n, d28$expo * exp(-6 + 0.3 * cos(d28$x / 2) - 0.4 * d28$z))
f28c <- "deaths ~ s(x, bs='tp', k=6) + s(z, bs='tp', k=5) + offset(log_expo)"
m28c <- gam(as.formula(f28c), family = poisson, data = d28, method = "REML")
nd28c <- cbind(nd28, log_expo = log(c(300, 1000, 2500, 4000, 500, 1500, 4800)))
pr28c <- predict(m28c, nd28c, se.fit = TRUE)
put("gam_poisson_tp_reml", c(gam_case(m28c, d28, f28c, "poisson"),
    list(rank = m28c$rank, coef_names = names(coef(m28c)), newdata = nd28c,
         fit_new = as.numeric(pr28c$fit), se_new = as.numeric(pr28c$se.fit))))
# 28d. 28b's model with select = TRUE: smoothCon's null.space.penalty adds a penalty on the tp term's null space (the
# linear function left after the constraint).
m28d <- gam(as.formula(f28b), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
            select = TRUE)
pr28d <- predict(m28d, nd28, se.fit = TRUE)
put("gam_binomial_cloglog_tp_select_reml", c(gam_case(m28d, d28, f28b, "binomial(link='cloglog')"),
    list(rank = m28d$rank, coef_names = names(coef(m28d)), newdata = nd28,
         fit_new = as.numeric(pr28d$fit), se_new = as.numeric(pr28d$se.fit))))
# 29. fs on its default tp base (smooth.construct.fs.smooth.spec, smooth.r: xt NULL gives base.bs "tp"), the form
# hierarchical GAMs write: smooth.construct.tp.smooth.spec builds the base on every row (no constraint, construct_tprs's
# column scaling, no smoothCon scale.penalty), then nat.param(type = 1) as for cr (section 24). 29a: smoothCon on section
# 24's data, with PredictMat at its new values (Predict.matrix.fs.interaction calls Predict.matrix.tprs.smooth).
# 29b: section 24b's REML fit at the tp base, predict on 24b's new data with se. 29c: the global-plus-group-curves form
# s(x) + s(x, f, bs = "fs") on 24b's data, both tp. 29d: 29c with select = TRUE. 29b to 29d are recorded for PR #55's
# question and not yet gated: the fit depends on the rotation LAPACK gives the null-space pair (eigenvalues ~1e-20).
sm29 <- smoothCon(s(x, f, bs = "fs", k = 6), d24)[[1]]
put("smoothcon_fs_tp", list(x = d24$x, group = as.integer(d24$f) - 1L, n_levels = 3L, k = 6L, label = sm29$label,
  X = sm29$X, S = sm29$S, rank = sm29$rank, P = sm29$P, C_rows = nrow(sm29$C), null_space_dim = sm29$null.space.dim,
  new_x = nd24$x, new_group = as.integer(nd24$f) - 1L, X_new = PredictMat(sm29, nd24)))
f29b <- "p ~ s(x, f, bs='fs', k=6)"
m29b <- gam(as.formula(f29b), family = binomial(link = "cloglog"), weights = n, data = d24b, method = "REML")
pr29b <- predict(m29b, nd24b, se.fit = TRUE)
put("gam_binomial_cloglog_fs_tp_reml", c(gam_case(m29b, d24b, f29b, "binomial(link='cloglog')"),
  list(rank = m29b$rank, coef_names = names(coef(m29b)), newdata = nd24b,
       fit_new = as.numeric(pr29b$fit), se_new = as.numeric(pr29b$se.fit))))
f29c <- "p ~ s(x) + s(x, f, bs='fs', k=6)"
m29c <- gam(as.formula(f29c), family = binomial(link = "cloglog"), weights = n, data = d24b, method = "REML")
pr29c <- predict(m29c, nd24b, se.fit = TRUE)
put("gam_binomial_cloglog_tp_fs_tp_reml", c(gam_case(m29c, d24b, f29c, "binomial(link='cloglog')"),
  list(rank = m29c$rank, coef_names = names(coef(m29c)), newdata = nd24b,
       fit_new = as.numeric(pr29c$fit), se_new = as.numeric(pr29c$se.fit))))
# 29d. 29c with select = TRUE: the fs penalties sum to full rank, so fs gets no extra penalty (as on cr, section 24e),
# and the tp s(x) gets its null-space penalty (as in 28d).
m29d <- gam(as.formula(f29c), family = binomial(link = "cloglog"), weights = n, data = d24b, method = "REML",
            select = TRUE)
pr29d <- predict(m29d, nd24b, se.fit = TRUE)
put("gam_binomial_cloglog_tp_fs_tp_select_reml", c(gam_case(m29d, d24b, f29c, "binomial(link='cloglog')"),
  list(select = TRUE, rank = m29d$rank, coef_names = names(coef(m29d)), newdata = nd24b,
       n_penalties = sapply(m29d$smooth, function(s) length(s$S)),
       fit_new = as.numeric(pr29d$fit), se_new = as.numeric(pr29d$se.fit))))
# 30. tp in bam(method = "fREML", discrete = TRUE). A one-covariate tp is not tensor.possible, so discrete.mf bins its
# covariate as one group, like cr; gam.setup builds the basis on the padded frame mf0 (smooth.construct.tp.smooth.spec:
# shift = colMeans over mf0, the unique values of mf0, construct_tprs's column norms over nrow(mf0) rows), then
# smoothCon's scale.penalty and colMeans constraint over mf0; the design at the data rows is Predict.matrix.tprs.smooth.
# shift and Xu are recorded (no gauge: they hold the frame): tp_shift and tp_xu for the first smooth, tp_terms for
# every tp or ts smooth (30b has two). 30a: 28b's model, predict on 28b's new data with se, and
# the summary s.table. 30b: 28c's Poisson model with an offset. 30c: 30a with select = TRUE.
tp_disc_extra <- function(b, nd) {
  pr <- predict(b, nd, se.fit = TRUE)
  c(list(newdata = nd, fit_new = as.numeric(pr$fit), se_new = as.numeric(pr$se.fit),
         tp_shift = b$smooth[[1]]$shift, tp_xu = as.numeric(b$smooth[[1]]$Xu),
         tp_terms = lapply(Filter(function(s) inherits(s, c("tprs.smooth", "ts.smooth")), b$smooth),
                           function(s) list(label = s$label, shift = s$shift, xu = as.numeric(s$Xu))),
         s_table = unname(summary(b)$s.table)), bam_rank(b))
}
b30a <- bam(as.formula(f28b), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
            discrete = TRUE)
put("bam_discrete_binomial_cloglog_tp", bam_disc_case(b30a, d28, f28b, "binomial(link='cloglog')",
                                                      tp_disc_extra(b30a, nd28)))
b30b <- bam(as.formula(f28c), family = poisson, data = d28, method = "fREML", discrete = TRUE)
put("bam_discrete_poisson_tp", bam_disc_case(b30b, d28, f28c, "poisson", tp_disc_extra(b30b, nd28c)))
b30c <- bam(as.formula(f28b), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
            discrete = TRUE, select = TRUE)
put("bam_discrete_binomial_cloglog_tp_select", bam_disc_case(b30c, d28, f28b, "binomial(link='cloglog')",
                                                             c(list(select = TRUE), tp_disc_extra(b30c, nd28))))
# 31. by= on tp. smoothCon (smooth.r) handles by for every basis alike: the tp basis is built on the covariate
# (shift, Xu and column norms over every row), scale.penalty on the un-multiplied X; a numeric by drops the
# sum-to-zero constraint (sd(by) > 0) and multiplies each row by it; a factor by keeps the constraint on the whole
# X and makes one copy per level, labelled s(x):f<level>. In discrete bam the basis is built on mf0 as in section
# 30. On section 28's data with a numeric z2 and a three-level factor g. 31a: p ~ s(x, by=z2, k=8) + s(z, bs="cr",
# k=6); 31b: p ~ g + s(x, by=g, k=6); each as a REML gam and a discrete bam, predict on new data with se. 31c: both
# with select = TRUE, as a REML gam and a discrete bam.
set.seed(31)
d31 <- d28[, c("x", "z", "n")]
d31$z2 <- runif(nrow(d31), 0.5, 2); d31$g <- factor(sample(c("a", "b", "c"), nrow(d31), TRUE))
d31$p <- rbinom(nrow(d31), d31$n, 1 - exp(-exp(-3.5 + 0.3 * d31$z2 * sin(d31$x / 1.6) + 0.3 * d31$z^2 +
                                               0.2 * (d31$g == "b") * cos(d31$x / 2)))) / d31$n
nd31 <- data.frame(x = c(-0.5, 0, 2.345, 5, 7.77, 10, 10.5), z = c(0, -1, 0.3, 0.9, -0.4, 1, 0.2),
                   z2 = c(1, 0.6, 1.9, 1.2, 0.8, 1.5, 1.1), g = factor(c("a", "b", "c", "a", "b", "c", "a")))
f31a <- "p ~ s(x, by=z2, k=8) + s(z, bs='cr', k=6)"
f31b <- "p ~ g + s(x, by=g, k=6)"
by_extra <- function(m, nd, sel = FALSE) {
  pr <- predict(m, nd, se.fit = TRUE)
  c(list(select = sel, newdata = nd, fit_new = as.numeric(pr$fit), se_new = as.numeric(pr$se.fit)), bam_rank(m))
}
for (f31 in list(list("a", f31a), list("b", f31b))) {
  tag <- if (f31[[1]] == "a") "tp_by_numeric" else "tp_by_factor"
  for (sel in c(FALSE, TRUE)) {
    m31 <- gam(as.formula(f31[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
               select = sel)
    put(paste0("gam_binomial_cloglog_", tag, if (sel) "_select" else "", "_reml"),
        c(gam_case(m31, d31, f31[[2]], "binomial(link='cloglog')"), by_extra(m31, nd31, sel)))
  }
  for (sel in c(FALSE, TRUE)) {
    b31 <- bam(as.formula(f31[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "fREML",
               discrete = TRUE, select = sel)
    put(paste0("bam_discrete_binomial_cloglog_", tag, if (sel) "_select" else ""),
        bam_disc_case(b31, d31, f31[[2]], "binomial(link='cloglog')", by_extra(b31, nd31, sel)))
  }
}
# 32. the shrinkage thin-plate smooth, bs = "ts" (smooth.construct.ts.smooth.spec, smooth.r): the tp construction with
# attr(object, "shrink") <- 0.1, which replaces the M = 2 zero eigenvalues of construct_tprs's penalty by 0.1 times its
# smallest positive one (before smoothCon's scale.penalty), so null.space.dim is 0 and rank k. Prediction is
# Predict.matrix.tprs.smooth. On section 28's data. 32a: smoothCon(s(x, bs = "ts", k = 8), absorb.cons = TRUE), X and S
# (up to tp's eigenvector gauge). 32b: p ~ s(x, bs = "ts") + s(z, bs = "cr", k = 6) as a REML gam, predict on new data
# with se. 32c: 32b with select = TRUE (smoothCon's null.space.penalty finds no unpenalised space in a ts term, so
# only the cr term gains a penalty). 32d: 32b as a discrete bam, with the shift, Xu and the summary s.table.
sc32 <- smoothCon(s(x, bs = "ts", k = 8), d28, absorb.cons = TRUE)[[1]]
put("smoothcon_ts_k8", list(x = d28$x, k = 8, X = sc32$X, S = sc32$S[[1]], null_space_dim = sc32$null.space.dim,
                            rank = sc32$rank))
f32 <- "p ~ s(x, bs='ts') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m32 <- gam(as.formula(f32), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
             select = sel)
  put(paste0("gam_binomial_cloglog_ts", if (sel) "_select" else "", "_reml"),
      c(gam_case(m32, d28, f32, "binomial(link='cloglog')"), by_extra(m32, nd28, sel),
        list(n_penalties = length(m32$sp))))
}
b32d <- bam(as.formula(f32), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
            discrete = TRUE)
put("bam_discrete_binomial_cloglog_ts", bam_disc_case(b32d, d28, f32, "binomial(link='cloglog')",
                                                      tp_disc_extra(b32d, nd28)))
# 33. the shrinkage cubic regression spline, bs = "cs" (smooth.construct.cs.smooth.spec, smooth.r): the cr constructor
# with attr(object, "shrink") <- .1, which takes eigen(S, symmetric = TRUE) of crspl's penalty and sets the two null
# eigenvalues to 0.1 and then 0.01 times the smallest positive one (before smoothCon's scale.penalty), so
# null.space.dim is 0 and rank k. Unlike ts the two values differ, so S depends on which null eigenvector eigen returns
# first. On section 28's data. 33a: smooth.construct's S for cs and cr (unscaled, with the knots) and
# smoothCon(s(x, bs = "cs"), absorb.cons = TRUE)'s X and S. 33b: p ~ s(x, bs = "cs") + s(z, bs = "cr", k = 6) as a
# REML gam, predict on new data with se. 33c: 33b with select = TRUE (no unpenalised space in a cs term, so only the
# cr term gains a penalty). 33d: 33b as a discrete bam, with the summary s.table. 33e: the order dependence, on a
# linear truth in x: 33b's model, and the same model with the null pair's order swapped (a cr constructor that applies
# the shrinkage with eigen's last two vectors exchanged); recorded for docs/DEFERRED.md, not gated.
cs33 <- smooth.construct(s(x, bs = "cs", k = 10), d28, NULL)
cr33 <- smooth.construct(s(x, bs = "cr", k = 10), d28, NULL)
sc33 <- smoothCon(s(x, bs = "cs", k = 10), d28, absorb.cons = TRUE)[[1]]
put("smoothcon_cs_k10", list(x = d28$x, k = 10, knots = cr33$xp, S_cs_raw = cs33$S[[1]], S_cr_raw = cr33$S[[1]],
                             X = sc33$X, S = sc33$S[[1]], null_space_dim = sc33$null.space.dim, rank = sc33$rank))
f33 <- "p ~ s(x, bs='cs') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m33 <- gam(as.formula(f33), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
             select = sel)
  put(paste0("gam_binomial_cloglog_cs", if (sel) "_select" else "", "_reml"),
      c(gam_case(m33, d28, f33, "binomial(link='cloglog')"), by_extra(m33, nd28, sel),
        list(n_penalties = length(m33$sp))))
}
b33d <- bam(as.formula(f33), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
            discrete = TRUE)
pr33d <- predict(b33d, nd28, se.fit = TRUE)
put("bam_discrete_binomial_cloglog_cs", bam_disc_case(b33d, d28, f33, "binomial(link='cloglog')",
    c(list(newdata = nd28, fit_new = as.numeric(pr33d$fit), se_new = as.numeric(pr33d$se.fit),
           s_table = unname(summary(b33d)$s.table)), bam_rank(b33d))))
smooth.construct.csswap.smooth.spec <- function(object, data, knots) {
  object <- smooth.construct.cr.smooth.spec(object, data, knots)
  S <- object$S[[1]]; nk <- ncol(S); es <- eigen(S, symmetric = TRUE)
  es$vectors[, c(nk - 1, nk)] <- es$vectors[, c(nk, nk - 1)]
  es$values[nk - 1] <- es$values[nk - 2] * .1; es$values[nk] <- es$values[nk - 1] * .1
  object$S[[1]] <- es$vectors %*% (as.numeric(es$values) * t(es$vectors))
  object$rank <- nk; object$null.space.dim <- 0
  object
}
d33e <- d28[, c("x", "z", "n")]
set.seed(33)
d33e$p <- rbinom(nrow(d33e), d33e$n, 1 - exp(-exp(-3.5 + 0.08 * d33e$x + 0.3 * d33e$z^2))) / d33e$n
m33e <- gam(as.formula(f33), family = binomial(link = "cloglog"), weights = n, data = d33e, method = "REML")
m33es <- gam(p ~ s(x, bs = "csswap") + s(z, bs = "cr", k = 6), family = binomial(link = "cloglog"), weights = n,
             data = d33e, method = "REML")
put("gam_binomial_cloglog_cs_linear_reml", c(gam_case(m33e, d33e, f33, "binomial(link='cloglog')"),
    list(eta_swapped = as.numeric(m33es$linear.predictors), sp_swapped = unname(m33es$sp),
         edf_swapped = sapply(m33es$smooth, function(sm) sum(m33es$edf[sm$first.para:sm$last.para])))))
# 34. the P-spline, bs = "ps" (smooth.construct.ps.smooth.spec, smooth.r), at the default m = c(2, 2): cubic B-splines
# (splines::spline.des) on nk + 2 m[1] + 2 evenly spaced knots over the data range widened by 0.1% each side, and the
# second-difference penalty crossprod(diff(diag(k), differences = 2)); smoothCon's scale.penalty and colMeans
# constraint as for cr. Prediction (Predict.matrix.pspline.smooth) extrapolates linearly outside the inner knot range.
# On section 28's data. 34a: smoothCon(s(x, bs = "ps")) with and without absorb.cons, and PredictMat of the absorbed
# smooth at points inside and outside the inner knots. 34b: p ~ s(x, bs = "ps") + s(z, bs = "cr", k = 6) as a REML
# gam, predict on new data with se. 34c: 34b with select = TRUE.
sc34r <- smoothCon(s(x, bs = "ps"), d28, absorb.cons = FALSE)[[1]]
sc34 <- smoothCon(s(x, bs = "ps"), d28, absorb.cons = TRUE)[[1]]
x34p <- c(-0.5, -0.01, 0, 3.3, 9.99, 10, 10.5, 12)
put("smoothcon_ps_k10", list(x = d28$x, k = 10, knots = sc34r$knots, X_raw = sc34r$X, S_raw = sc34r$S[[1]],
                             X = sc34$X, S = sc34$S[[1]], rank = sc34$rank, null_space_dim = sc34$null.space.dim,
                             x_pred = x34p, X_pred = PredictMat(sc34, data.frame(x = x34p))))
f34 <- "p ~ s(x, bs='ps') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m34 <- gam(as.formula(f34), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
             select = sel)
  put(paste0("gam_binomial_cloglog_ps", if (sel) "_select" else "", "_reml"),
      c(gam_case(m34, d28, f34, "binomial(link='cloglog')"), by_extra(m34, nd28, sel),
        list(n_penalties = length(m34$sp))))
}
# 34d: 34b as bam(method = "fREML", discrete = TRUE). A one-covariate ps is not tensor.possible, so discrete.mf bins x
# as one group; gam.setup builds the basis on the padded frame mf0, so the knots come from mf0's range (the binned
# values) and scale.penalty and the colMeans constraint from its rows; the design at the binned data rows is
# Predict.matrix.pspline.smooth. The knots and the unit constraint direction (con_dir, section 17) are recorded: B-spline
# rows sum to one, so the knots and scale.penalty are the same over mf0 and the data rows, and only the constraint
# holds the frame (eta does not see it). 34e: 34d with select = TRUE.
for (sel in c(FALSE, TRUE)) {
  b34 <- bam(as.formula(f34), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
             discrete = TRUE, select = sel)
  put(paste0("bam_discrete_binomial_cloglog_ps", if (sel) "_select" else ""),
      bam_disc_case(b34, d28, f34, "binomial(link='cloglog')",
                    c(by_extra(b34, nd28, sel), list(ps_knots = b34$smooth[[1]]$knots,
                                                     ps_constraint = con_dir(b34$smooth[[1]]),
                                                     n_penalties = length(b34$sp)))))
}
# 35. the cyclic cubic regression spline, bs = "cc" (smooth.construct.cc.smooth.spec, smooth.r): k knots by
# place.knots (evenly through the sorted unique x, ends at the extremes), the getBD band matrices B and D with
# BD = solve(B, D), the penalty t(D) %*% BD, k - 1 columns (the end knots share a coefficient); smoothCon's
# scale.penalty and colMeans constraint as for cr. Prediction (Predict.matrix.cyclic.smooth) wraps x outside the
# knots back into their range (cwrap). On section 28's data. 35a: smoothCon(s(x, bs = "cc")) with and without
# absorb.cons, and PredictMat at points inside and outside the knots. 35b: p ~ s(x, bs = "cc") + s(z, bs = "cr", k = 6)
# as a REML gam, predict on new data with se. 35c: 35b with select = TRUE.
sc35r <- smoothCon(s(x, bs = "cc"), d28, absorb.cons = FALSE)[[1]]
sc35 <- smoothCon(s(x, bs = "cc"), d28, absorb.cons = TRUE)[[1]]
x35p <- c(-0.5, -0.01, 0, 3.3, 9.99, 10, 10.5, 12, 23.7)
put("smoothcon_cc_k10", list(x = d28$x, k = 10, knots = sc35r$xp, BD = sc35r$BD, X_raw = sc35r$X,
                             S_raw = sc35r$S[[1]], X = sc35$X, S = sc35$S[[1]], rank = sc35$rank,
                             null_space_dim = sc35$null.space.dim, x_pred = x35p,
                             X_pred = PredictMat(sc35, data.frame(x = x35p))))
f35 <- "p ~ s(x, bs='cc') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m35 <- gam(as.formula(f35), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
             select = sel)
  put(paste0("gam_binomial_cloglog_cc", if (sel) "_select" else "", "_reml"),
      c(gam_case(m35, d28, f35, "binomial(link='cloglog')"), by_extra(m35, nd28, sel),
        list(n_penalties = length(m35$sp))))
}
# 35d: 35b as bam(method = "fREML", discrete = TRUE). A one-covariate cc is not tensor.possible, so discrete.mf bins x
# as one group; gam.setup builds the basis on the padded frame mf0, so place.knots runs over mf0's sorted unique values
# (the binned values), and scale.penalty and the colMeans constraint over its rows; the design at the binned data rows
# is Predict.matrix.cyclic.smooth. The knots and the unit constraint direction (con_dir, section 17) are recorded.
# 35e: 35d with select = TRUE.
for (sel in c(FALSE, TRUE)) {
  b35 <- bam(as.formula(f35), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
             discrete = TRUE, select = sel)
  put(paste0("bam_discrete_binomial_cloglog_cc", if (sel) "_select" else ""),
      bam_disc_case(b35, d28, f35, "binomial(link='cloglog')",
                    c(by_extra(b35, nd28, sel), list(cc_knots = b35$smooth[[1]]$xp,
                                                     cc_constraint = con_dir(b35$smooth[[1]]),
                                                     n_penalties = length(b35$sp)))))
}
# 36. the gaussian family with the identity link (free scale). On section 28's data with a gaussian response y.
# gam(method = "REML") profiles the scale out of the REML score (gam.fit3.r; Fletcher's scale.est is reported
# as sig2); bam(method = "fREML", discrete = TRUE) estimates it inside Sl.fitChol (bgam.fitd, bam.r), with
# log(phi) appended to the log(sp) vector. se uses the estimated scale. 36a: y ~ s(x, bs = "cr") + s(z, bs = "cr",
# k = 6) as a REML gam, predict on new data with se; 36b: 36a with select = TRUE; 36c, 36d: 36a and 36b as
# bam(discrete = TRUE), with vcov's Vp and Ve. sig2 is recorded beside each.
set.seed(36)
d28$y <- 2 + sin(d28$x / 1.6) + 0.5 * d28$z^2 + rnorm(nrow(d28), sd = 0.4)
f36 <- "y ~ s(x, bs='cr') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m36 <- gam(as.formula(f36), family = gaussian, data = d28, method = "REML", select = sel)
  put(paste0("gam_gaussian_cr", if (sel) "_select" else "", "_reml"),
      c(gam_case(m36, d28, f36, "gaussian"), by_extra(m36, nd28, sel),
        list(n_penalties = length(m36$sp), sig2 = m36$sig2, scale_est = m36$scale.estimated)))
  b36 <- bam(as.formula(f36), family = gaussian, data = d28, method = "fREML", discrete = TRUE, select = sel)
  put(paste0("bam_discrete_gaussian_cr", if (sel) "_select" else ""),
      bam_disc_case(b36, d28, f36, "gaussian",
                    c(by_extra(b36, nd28, sel), list(n_penalties = length(b36$sp), sig2 = b36$sig2,
                                                     Vp = unname(vcov(b36)), Ve = unname(vcov(b36, freq = TRUE))))))
}
# 37. the Gamma family with the log link (free scale, non-canonical). On section 28's data with a positive
# response y37 (shape 4). gam(method = "REML") estimates log(phi) as one more coordinate of the outer Newton
# search, using fix.family.ls's Gamma ls (gam.fit3.r); sig2 and se use Fletcher's scale.est. 37a: y37 ~ s(x,
# bs = "cr") + s(z, bs = "cr", k = 6) as a REML gam, predict on new data with se; 37b: 37a with select = TRUE.
# 37c, 37d: 37a and 37b as bam(method = "fREML", discrete = TRUE): bgam.fitd's scale <= 0 branch with
# additive = FALSE (beta step control kept, log(phi) appended to the log(sp) vector), with vcov's Vp and Ve.
set.seed(37)
d28$y37 <- rgamma(nrow(d28), shape = 4, rate = 4 / exp(0.5 + 0.6 * sin(d28$x / 1.6) + 0.4 * d28$z^2))
f37 <- "y37 ~ s(x, bs='cr') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m37 <- gam(as.formula(f37), family = Gamma(link = "log"), data = d28, method = "REML", select = sel)
  put(paste0("gam_gamma_log_cr", if (sel) "_select" else "", "_reml"),
      c(gam_case(m37, d28, f37, "Gamma(link='log')"), by_extra(m37, nd28, sel),
        list(n_penalties = length(m37$sp), sig2 = m37$sig2, reml_scale = m37$reml.scale,
             scale_est = m37$scale.estimated)))
  b37 <- bam(as.formula(f37), family = Gamma(link = "log"), data = d28, method = "fREML", discrete = TRUE,
             select = sel)
  put(paste0("bam_discrete_gamma_log_cr", if (sel) "_select" else ""),
      bam_disc_case(b37, d28, f37, "Gamma(link='log')",
                    c(by_extra(b37, nd28, sel), list(n_penalties = length(b37$sp), sig2 = b37$sig2,
                                                     Vp = unname(vcov(b37)), Ve = unname(vcov(b37, freq = TRUE))))))
}
# 38. the quasipoisson family (log link, free scale). On section 28's data with an overdispersed count response
# y38 (negative binomial, size 3). gam(method = "REML") estimates log(phi) as one more coordinate of the outer
# Newton search with fix.family.ls's quasi ls (extended quasi-likelihood, -nobs/2 log(phi) + const); bam's
# bgam.fitd takes its scale <= 0 branch with additive = FALSE. 38a: y38 ~ s(x, bs = "cr") + s(z, bs = "cr", k = 6)
# as a REML gam, predict on new data with se; 38b: 38a with select = TRUE; 38c, 38d: 38a and 38b as
# bam(method = "fREML", discrete = TRUE), with vcov's Vp and Ve. sig2 is recorded beside each.
set.seed(38)
d28$y38 <- rnbinom(nrow(d28), size = 3, mu = exp(1 + 0.6 * sin(d28$x / 1.6) + 0.4 * d28$z^2))
f38 <- "y38 ~ s(x, bs='cr') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m38 <- gam(as.formula(f38), family = quasipoisson, data = d28, method = "REML", select = sel)
  put(paste0("gam_quasipoisson_cr", if (sel) "_select" else "", "_reml"),
      c(gam_case(m38, d28, f38, "quasipoisson"), by_extra(m38, nd28, sel),
        list(n_penalties = length(m38$sp), sig2 = m38$sig2, reml_scale = m38$reml.scale,
             scale_est = m38$scale.estimated)))
  b38 <- bam(as.formula(f38), family = quasipoisson, data = d28, method = "fREML", discrete = TRUE, select = sel)
  put(paste0("bam_discrete_quasipoisson_cr", if (sel) "_select" else ""),
      bam_disc_case(b38, d28, f38, "quasipoisson",
                    c(by_extra(b38, nd28, sel), list(n_penalties = length(b38$sp), sig2 = b38$sig2,
                                                     Vp = unname(vcov(b38)), Ve = unname(vcov(b38, freq = TRUE))))))
}
# 39. the quasibinomial family (logit link, free scale). On section 28's data with an overdispersed proportion p39
# (beta-binomial: a Beta(4 mu, 4 (1 - mu)) success probability per row, then n trials), weights n. As for section 38,
# gam(method = "REML") estimates log(phi) as one more Newton coordinate with fix.family.ls's quasi ls, and bam's
# bgam.fitd takes its scale <= 0 branch with additive = FALSE; quasibinomial()$initialize is binomial's
# (mustart <- (weights * y + 0.5) / (weights + 1)). 39a: p39 ~ s(x, bs = "cr") + s(z, bs = "cr", k = 6) as a REML
# gam, predict on new data with se; 39b: 39a with select = TRUE; 39c, 39d: 39a and 39b as bam(method = "fREML",
# discrete = TRUE), with vcov's Vp and Ve. sig2 is recorded beside each.
set.seed(39)
mu39 <- plogis(-1 + 0.6 * sin(d28$x / 1.6) + 0.5 * d28$z^2)
d28$p39 <- rbinom(nrow(d28), d28$n, rbeta(nrow(d28), 4 * mu39, 4 * (1 - mu39))) / d28$n
f39 <- "p39 ~ s(x, bs='cr') + s(z, bs='cr', k=6)"
for (sel in c(FALSE, TRUE)) {
  m39 <- gam(as.formula(f39), family = quasibinomial, weights = n, data = d28, method = "REML", select = sel)
  put(paste0("gam_quasibinomial_cr", if (sel) "_select" else "", "_reml"),
      c(gam_case(m39, d28, f39, "quasibinomial"), by_extra(m39, nd28, sel),
        list(n_penalties = length(m39$sp), sig2 = m39$sig2, reml_scale = m39$reml.scale,
             scale_est = m39$scale.estimated)))
  b39 <- bam(as.formula(f39), family = quasibinomial, weights = n, data = d28, method = "fREML", discrete = TRUE,
             select = sel)
  put(paste0("bam_discrete_quasibinomial_cr", if (sel) "_select" else ""),
      bam_disc_case(b39, d28, f39, "quasibinomial",
                    c(by_extra(b39, nd28, sel), list(n_penalties = length(b39$sp), sig2 = b39$sig2,
                                                     Vp = unname(vcov(b39)), Ve = unname(vcov(b39, freq = TRUE))))))
}
# 40. the Gamma family with R's default inverse link (free scale; canonical up to sign). On section 37's data
# (y37, shape 4). As section 37, with Gamma() in place of Gamma(link = "log"). 40a: y37 ~ s(x, bs = "cr") + s(z,
# bs = "cr", k = 6) as a REML gam, predict on new data with se; 40b: 40a with select = TRUE; 40c, 40d: 40a and 40b
# as bam(method = "fREML", discrete = TRUE), with vcov's Vp and Ve. sig2 is recorded beside each.
for (sel in c(FALSE, TRUE)) {
  m40 <- gam(as.formula(f37), family = Gamma(), data = d28, method = "REML", select = sel)
  put(paste0("gam_gamma_inverse_cr", if (sel) "_select" else "", "_reml"),
      c(gam_case(m40, d28, f37, "Gamma"), by_extra(m40, nd28, sel),
        list(n_penalties = length(m40$sp), sig2 = m40$sig2, reml_scale = m40$reml.scale,
             scale_est = m40$scale.estimated)))
  b40 <- bam(as.formula(f37), family = Gamma(), data = d28, method = "fREML", discrete = TRUE, select = sel)
  put(paste0("bam_discrete_gamma_inverse_cr", if (sel) "_select" else ""),
      bam_disc_case(b40, d28, f37, "Gamma",
                    c(by_extra(b40, nd28, sel), list(n_penalties = length(b40$sp), sig2 = b40$sig2,
                                                     Vp = unname(vcov(b40)), Ve = unname(vcov(b40, freq = TRUE))))))
}
# 41. the Gamma family with the identity link (free scale, non-canonical), the last of Gamma's R links. On
# section 37's data (y37, shape 4; its mean is above 0.9, so the fitted mu stays positive). As section 40, with
# Gamma(link = "identity"). 41a: y37 ~ s(x, bs = "cr") + s(z, bs = "cr", k = 6) as a REML gam, predict on new data
# with se; 41b: 41a with select = TRUE; 41c, 41d: 41a and 41b as bam(method = "fREML", discrete = TRUE), with vcov's
# Vp and Ve. sig2 is recorded beside each.
for (sel in c(FALSE, TRUE)) {
  m41 <- gam(as.formula(f37), family = Gamma(link = "identity"), data = d28, method = "REML", select = sel)
  put(paste0("gam_gamma_identity_cr", if (sel) "_select" else "", "_reml"),
      c(gam_case(m41, d28, f37, "Gamma(link='identity')"), by_extra(m41, nd28, sel),
        list(n_penalties = length(m41$sp), sig2 = m41$sig2, reml_scale = m41$reml.scale,
             scale_est = m41$scale.estimated)))
  b41 <- bam(as.formula(f37), family = Gamma(link = "identity"), data = d28, method = "fREML", discrete = TRUE,
             select = sel)
  put(paste0("bam_discrete_gamma_identity_cr", if (sel) "_select" else ""),
      bam_disc_case(b41, d28, f37, "Gamma(link='identity')",
                    c(by_extra(b41, nd28, sel), list(n_penalties = length(b41$sp), sig2 = b41$sig2,
                                                     Vp = unname(vcov(b41)), Ve = unname(vcov(b41, freq = TRUE))))))
}
# 42. by= on ts. smooth.construct.ts.smooth.spec is the tp constructor with attr(object, "shrink"), and smoothCon
# (smooth.r) handles by for it exactly as for tp (section 31): a numeric by drops the sum-to-zero constraint and
# multiplies each row; a factor by keeps the constraint on the whole X and makes one copy per level. On section 31's
# data. 42a: p ~ s(x, bs = "ts", by = z2, k = 8) + s(z, bs = "cr", k = 6); 42b: p ~ g + s(x, bs = "ts", by = g, k = 6);
# each as a REML gam and a discrete bam, with and without select = TRUE, predict on new data with se.
f42a <- "p ~ s(x, bs='ts', by=z2, k=8) + s(z, bs='cr', k=6)"
f42b <- "p ~ g + s(x, bs='ts', by=g, k=6)"
for (f42 in list(list("a", f42a), list("b", f42b))) {
  tag <- if (f42[[1]] == "a") "ts_by_numeric" else "ts_by_factor"
  for (sel in c(FALSE, TRUE)) {
    m42 <- gam(as.formula(f42[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
               select = sel)
    put(paste0("gam_binomial_cloglog_", tag, if (sel) "_select" else "", "_reml"),
        c(gam_case(m42, d31, f42[[2]], "binomial(link='cloglog')"), by_extra(m42, nd31, sel)))
    b42 <- bam(as.formula(f42[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "fREML",
               discrete = TRUE, select = sel)
    put(paste0("bam_discrete_binomial_cloglog_", tag, if (sel) "_select" else ""),
        bam_disc_case(b42, d31, f42[[2]], "binomial(link='cloglog')", by_extra(b42, nd31, sel)))
  }
}
# 43. by= on cs. smooth.construct.cs.smooth.spec is the cr constructor with attr(object, "shrink") (section 33), and
# smoothCon (smooth.r) handles by for it exactly as for cr: a numeric by drops the sum-to-zero constraint and multiplies
# each row; a factor by keeps the constraint on the whole X and makes one copy per level. On section 31's data (a
# curved truth in x). 43a: p ~ s(x, bs = "cs", by = z2, k = 8) + s(z, bs = "cr", k = 6); 43b: p ~ g + s(x, bs = "cs",
# by = g, k = 6); each as a REML gam and a discrete bam, with and without select = TRUE, predict on new data with se.
# The REML gams also record the same fit with the null pair's order swapped (section 33's csswap), so the test can
# report how far the order moves mgcv's own fit (docs/DEFERRED.md's cs line).
f43a <- "p ~ s(x, bs='cs', by=z2, k=8) + s(z, bs='cr', k=6)"
f43b <- "p ~ g + s(x, bs='cs', by=g, k=6)"
for (f43 in list(list("a", f43a), list("b", f43b))) {
  tag <- if (f43[[1]] == "a") "cs_by_numeric" else "cs_by_factor"
  for (sel in c(FALSE, TRUE)) {
    m43 <- gam(as.formula(f43[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
               select = sel)
    m43s <- gam(as.formula(sub("'cs'", "'csswap'", f43[[2]])), family = binomial(link = "cloglog"), weights = n,
                data = d31, method = "REML", select = sel)
    put(paste0("gam_binomial_cloglog_", tag, if (sel) "_select" else "", "_reml"),
        c(gam_case(m43, d31, f43[[2]], "binomial(link='cloglog')"), by_extra(m43, nd31, sel),
          list(eta_swapped = as.numeric(m43s$linear.predictors))))
    b43 <- bam(as.formula(f43[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "fREML",
               discrete = TRUE, select = sel)
    put(paste0("bam_discrete_binomial_cloglog_", tag, if (sel) "_select" else ""),
        bam_disc_case(b43, d31, f43[[2]], "binomial(link='cloglog')", by_extra(b43, nd31, sel)))
  }
}
# 44. by= on ps. smoothCon (smooth.r) handles by for smooth.construct.ps.smooth.spec as for every basis (section 31):
# the knots come from the whole column's range and scale.penalty from the un-multiplied X; a numeric by drops the
# sum-to-zero constraint and multiplies each row; a factor by keeps the constraint on the whole X and makes one copy
# per level. Prediction is Predict.matrix.pspline.smooth (linear outside the inner knots; nd31 has x outside the
# range). On section 31's data. 44a: p ~ s(x, bs = "ps", by = z2, k = 8) + s(z, bs = "cr", k = 6); 44b: p ~ g + s(x,
# bs = "ps", by = g, k = 6); each as a REML gam and a discrete bam, with and without select = TRUE.
f44a <- "p ~ s(x, bs='ps', by=z2, k=8) + s(z, bs='cr', k=6)"
f44b <- "p ~ g + s(x, bs='ps', by=g, k=6)"
for (f44 in list(list("a", f44a), list("b", f44b))) {
  tag <- if (f44[[1]] == "a") "ps_by_numeric" else "ps_by_factor"
  for (sel in c(FALSE, TRUE)) {
    m44 <- gam(as.formula(f44[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
               select = sel)
    put(paste0("gam_binomial_cloglog_", tag, if (sel) "_select" else "", "_reml"),
        c(gam_case(m44, d31, f44[[2]], "binomial(link='cloglog')"), by_extra(m44, nd31, sel)))
    b44 <- bam(as.formula(f44[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "fREML",
               discrete = TRUE, select = sel)
    put(paste0("bam_discrete_binomial_cloglog_", tag, if (sel) "_select" else ""),
        bam_disc_case(b44, d31, f44[[2]], "binomial(link='cloglog')", by_extra(b44, nd31, sel)))
  }
}
# 45. by= on cc. smoothCon (smooth.r) handles by for smooth.construct.cc.smooth.spec as for every basis (section 31):
# the knots come from the whole column (place.knots) and scale.penalty from the un-multiplied X; a numeric by drops the
# sum-to-zero constraint and multiplies each row; a factor by keeps the constraint on the whole X and makes one copy
# per level. Prediction is Predict.matrix.cyclic.smooth (x outside the knots wrapped back; nd31 has x outside the
# range). On section 31's data. 45a: p ~ s(x, bs = "cc", by = z2, k = 8) + s(z, bs = "cr", k = 6); 45b: p ~ g + s(x,
# bs = "cc", by = g, k = 6); each as a REML gam and a discrete bam, with and without select = TRUE.
f45a <- "p ~ s(x, bs='cc', by=z2, k=8) + s(z, bs='cr', k=6)"
f45b <- "p ~ g + s(x, bs='cc', by=g, k=6)"
for (f45 in list(list("a", f45a), list("b", f45b))) {
  tag <- if (f45[[1]] == "a") "cc_by_numeric" else "cc_by_factor"
  for (sel in c(FALSE, TRUE)) {
    m45 <- gam(as.formula(f45[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
               select = sel)
    put(paste0("gam_binomial_cloglog_", tag, if (sel) "_select" else "", "_reml"),
        c(gam_case(m45, d31, f45[[2]], "binomial(link='cloglog')"), by_extra(m45, nd31, sel)))
    b45 <- bam(as.formula(f45[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "fREML",
               discrete = TRUE, select = sel)
    put(paste0("bam_discrete_binomial_cloglog_", tag, if (sel) "_select" else ""),
        bam_disc_case(b45, d31, f45[[2]], "binomial(link='cloglog')", by_extra(b45, nd31, sel)))
  }
}
# 46. supplied knots on cc (smooth.construct.cc.smooth.spec, smooth.r): k <- knots[[term]]; two values are a range,
# placed with the data by place.knots(c(k, x), nk); otherwise the vector is used as it is (a length other than nk
# stops). 46a: a range wider than the data, c(-0.5, 10.5); 46b: a full vector of k = 8 knots. On section 28's data,
# p ~ s(x, bs = "cc", k = 8) + s(z, bs = "cr", k = 6). For each: smoothCon's knots, X and S (absorbed), a REML gam and a
# discrete bam (gam.setup places the range with mf0's binned values), predict on new data with se, the knots used.
f46 <- "p ~ s(x, bs='cc', k=8) + s(z, bs='cr', k=6)"
k46 <- list(range = c(-0.5, 10.5), full = c(-0.2, 1, 2.6, 4.1, 5.5, 7.2, 8.8, 10.2))
for (tag in names(k46)) {
  kn <- list(x = k46[[tag]])
  sc46 <- smoothCon(s(x, bs = "cc", k = 8), d28, knots = kn, absorb.cons = TRUE)[[1]]
  put(paste0("smoothcon_cc_k8_knots_", tag), list(x = d28$x, k = 8, knots_in = kn$x, knots = sc46$xp, X = sc46$X,
                                                 S = sc46$S[[1]]))
  m46 <- gam(as.formula(f46), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
             knots = kn)
  put(paste0("gam_binomial_cloglog_cc_knots_", tag, "_reml"),
      c(gam_case(m46, d28, f46, "binomial(link='cloglog')"), by_extra(m46, nd28),
        list(knots_in = kn$x, cc_knots = m46$smooth[[1]]$xp)))
  b46 <- bam(as.formula(f46), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
             discrete = TRUE, knots = kn)
  put(paste0("bam_discrete_binomial_cloglog_cc_knots_", tag),
      bam_disc_case(b46, d28, f46, "binomial(link='cloglog')",
                    c(by_extra(b46, nd28), list(knots_in = kn$x, cc_knots = b46$smooth[[1]]$xp))))
}
# 46c: the same knots on a cc smooth with by= (on section 31's data): smoothCon handles by after the constructor, so
# the knots are the constructor's. Numeric by (45a's formula) and factor by (45b's with k = 8, so the full vector
# fits), each with the range and the full vector, as a REML gam and a discrete bam. The knots used (xp of the first
# cc smooth) are recorded.
f46cb <- "p ~ g + s(x, bs='cc', by=g, k=8)"
for (f46c in list(list("numeric", f45a), list("factor", f46cb))) {
  for (tag in names(k46)) {
    kn <- list(x = k46[[tag]])
    m46c <- gam(as.formula(f46c[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
                knots = kn)
    put(paste0("gam_binomial_cloglog_cc_by_", f46c[[1]], "_knots_", tag, "_reml"),
        c(gam_case(m46c, d31, f46c[[2]], "binomial(link='cloglog')"), by_extra(m46c, nd31),
          list(knots_in = kn$x, cc_knots = m46c$smooth[[1]]$xp)))
    b46c <- bam(as.formula(f46c[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31,
                method = "fREML", discrete = TRUE, knots = kn)
    put(paste0("bam_discrete_binomial_cloglog_cc_by_", f46c[[1]], "_knots_", tag),
        bam_disc_case(b46c, d31, f46c[[2]], "binomial(link='cloglog')",
                      c(by_extra(b46c, nd31), list(knots_in = kn$x, cc_knots = b46c$smooth[[1]]$xp))))
  }
}
# 47. supplied knots on ps (smooth.construct.ps.smooth.spec, smooth.r): k <- knots[[term]]; two values are a range
# (it must include the data) widened by 0.1% each side, over which nk + 2 * m[1] + 2 evenly spaced knots are laid as
# for the data range; otherwise the vector is used as it is and must have nk + 2 * m[1] + 2 values (k + 4 at
# m = c(2, 2)), or it stops. 47a: a range wider than the data, c(-0.5, 10.5); 47b: a full, uneven vector of k + 4 = 12
# knots whose inner range [-0.05, 10.05] covers the data. On section 28's data, p ~ s(x, bs = "ps", k = 8) +
# s(z, bs = "cr", k = 6). For each: smoothCon's knots, X and S (absorbed), a REML gam and a discrete bam, predict on
# new data with se (nd28 has x outside the inner knots), the knots used.
f47 <- "p ~ s(x, bs='ps', k=8) + s(z, bs='cr', k=6)"
k47 <- list(range = c(-0.5, 10.5), full = c(-3.3, -2.1, -1, -0.05, 1.8, 3.9, 5.2, 7.4, 10.05, 11.2, 12.5, 13.6))
for (tag in names(k47)) {
  kn <- list(x = k47[[tag]])
  sc47 <- smoothCon(s(x, bs = "ps", k = 8), d28, knots = kn, absorb.cons = TRUE)[[1]]
  put(paste0("smoothcon_ps_k8_knots_", tag), list(x = d28$x, k = 8, knots_in = kn$x, knots = sc47$knots, X = sc47$X,
                                                 S = sc47$S[[1]]))
  m47 <- gam(as.formula(f47), family = binomial(link = "cloglog"), weights = n, data = d28, method = "REML",
             knots = kn)
  put(paste0("gam_binomial_cloglog_ps_knots_", tag, "_reml"),
      c(gam_case(m47, d28, f47, "binomial(link='cloglog')"), by_extra(m47, nd28),
        list(knots_in = kn$x, ps_knots = m47$smooth[[1]]$knots)))
  b47 <- bam(as.formula(f47), family = binomial(link = "cloglog"), weights = n, data = d28, method = "fREML",
             discrete = TRUE, knots = kn)
  put(paste0("bam_discrete_binomial_cloglog_ps_knots_", tag),
      bam_disc_case(b47, d28, f47, "binomial(link='cloglog')",
                    c(by_extra(b47, nd28), list(knots_in = kn$x, ps_knots = b47$smooth[[1]]$knots))))
}
# 47c: the same knots on a ps smooth with by= (on section 31's data): smoothCon handles by after the constructor, so
# the knots are the constructor's. Numeric by (44a's formula, k = 8) and factor by (44b's with k = 8, so the full
# vector fits), each with the range and the full vector, as a REML gam and a discrete bam. The knots used (of the
# first ps smooth) are recorded.
f47cb <- "p ~ g + s(x, bs='ps', by=g, k=8)"
for (f47c in list(list("numeric", f44a), list("factor", f47cb))) {
  for (tag in names(k47)) {
    kn <- list(x = k47[[tag]])
    m47c <- gam(as.formula(f47c[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31, method = "REML",
                knots = kn)
    put(paste0("gam_binomial_cloglog_ps_by_", f47c[[1]], "_knots_", tag, "_reml"),
        c(gam_case(m47c, d31, f47c[[2]], "binomial(link='cloglog')"), by_extra(m47c, nd31),
          list(knots_in = kn$x, ps_knots = m47c$smooth[[1]]$knots)))
    b47c <- bam(as.formula(f47c[[2]]), family = binomial(link = "cloglog"), weights = n, data = d31,
                method = "fREML", discrete = TRUE, knots = kn)
    put(paste0("bam_discrete_binomial_cloglog_ps_by_", f47c[[1]], "_knots_", tag),
        bam_disc_case(b47c, d31, f47c[[2]], "binomial(link='cloglog')",
                      c(by_extra(b47c, nd31), list(knots_in = kn$x, ps_knots = b47c$smooth[[1]]$knots))))
  }
}
# 48. supplied knots on tp (smooth.construct.tp.smooth.spec, smooth.r; tprs_setup, tprs.c): knots[[term]] - shift
# (shift = mean(x) of the data) replace the unique data values as the points the eigen-basis is built on (Xd_strip
# drops ties), and the design is tps_g's [E(x, knots), T(x)] UZ at every data row. 48a: 20 uneven knots, some
# outside the data, with a tie; 48b: exactly k = 8 knots (tprs_setup's pure_knot branch: no eigen step). On section
# 28's data, p ~ s(x, bs = "tp", k = 8) + s(z, bs = "cr", k = 6). For each: smoothCon's X and S (absorbed), shift and
# Xu (the unique shifted knots), a REML gam and a discrete bam with predict on new data, and the fit's shift and Xu.
# 48c: 48a's knots on s(x, bs = "ts", k = 8). 48d: 48a's knots with by= on section 31's data: a numeric by
# (p ~ s(x, bs = "tp", by = z2, k = 8) + s(z, bs = "cr", k = 6)) and a factor by (p ~ g + s(x, bs = "tp", by = g,
# k = 8)).
k48 <- list(many = c(-0.8, -0.2, 0.3, 0.9, 1.4, 2, 2.6, 3.1, 3.1, 3.9, 4.4, 5, 5.7, 6.1, 6.9, 7.5, 8.2, 8.8, 9.6, 10.7),
            exact = c(-0.3, 1.2, 2.9, 4.1, 5.6, 7.0, 8.7, 10.4))
tp48 <- function(m) list(tp_shift = m$smooth[[1]]$shift, tp_xu = as.numeric(m$smooth[[1]]$Xu))
fit48 <- function(stem, f, d, nd, kn) {
  m <- gam(as.formula(f), family = binomial(link = "cloglog"), weights = n, data = d, method = "REML", knots = kn)
  put(paste0("gam_binomial_cloglog_", stem, "_reml"),
      c(gam_case(m, d, f, "binomial(link='cloglog')"), by_extra(m, nd), list(knots_in = kn$x), tp48(m)))
  b <- bam(as.formula(f), family = binomial(link = "cloglog"), weights = n, data = d, method = "fREML",
           discrete = TRUE, knots = kn)
  put(paste0("bam_discrete_binomial_cloglog_", stem),
      bam_disc_case(b, d, f, "binomial(link='cloglog')", c(by_extra(b, nd), list(knots_in = kn$x), tp48(b))))
}
for (tag in names(k48)) {
  kn <- list(x = k48[[tag]])
  sc48 <- smoothCon(s(x, bs = "tp", k = 8), d28, knots = kn, absorb.cons = TRUE)[[1]]
  put(paste0("smoothcon_tp_k8_knots_", tag), list(x = d28$x, k = 8, knots_in = kn$x, X = sc48$X, S = sc48$S[[1]],
                                                 tp_shift = sc48$shift, tp_xu = as.numeric(sc48$Xu)))
  fit48(paste0("tp_knots_", tag), "p ~ s(x, bs='tp', k=8) + s(z, bs='cr', k=6)", d28, nd28, kn)
}
fit48("ts_knots_many", "p ~ s(x, bs='ts', k=8) + s(z, bs='cr', k=6)", d28, nd28, list(x = k48$many))
fit48("tp_by_numeric_knots_many", "p ~ s(x, bs='tp', by=z2, k=8) + s(z, bs='cr', k=6)", d31, nd31,
      list(x = k48$many))
fit48("tp_by_factor_knots_many", "p ~ g + s(x, bs='tp', by=g, k=8)", d31, nd31, list(x = k48$many))
# 48e: no knots, but the data have exactly k = 8 distinct values (a banded covariate): tprs_setup's pure_knot branch
# (Xu->r == k) is taken whatever knots are, so the eigen step is skipped here too. Section 28's frame with x replaced
# by 8 levels in turn; smoothCon's X, S, shift and Xu, and a REML gam and a discrete bam with predict on new data.
d48e <- d28; d48e$x <- rep(c(0, 1, 2.5, 3, 4.2, 6, 7.1, 9), length.out = nrow(d28))
sc48e <- smoothCon(s(x, bs = "tp", k = 8), d48e, absorb.cons = TRUE)[[1]]
put("smoothcon_tp_k8_eight_values", list(x = d48e$x, k = 8, X = sc48e$X, S = sc48e$S[[1]], tp_shift = sc48e$shift,
                                         tp_xu = as.numeric(sc48e$Xu)))
f48e <- "p ~ s(x, bs='tp', k=8) + s(z, bs='cr', k=6)"
m48e <- gam(as.formula(f48e), family = binomial(link = "cloglog"), weights = n, data = d48e, method = "REML")
put("gam_binomial_cloglog_tp_eight_values_reml",
    c(gam_case(m48e, d48e, f48e, "binomial(link='cloglog')"), by_extra(m48e, nd28), tp48(m48e)))
b48e <- bam(as.formula(f48e), family = binomial(link = "cloglog"), weights = n, data = d48e, method = "fREML",
            discrete = TRUE)
put("bam_discrete_binomial_cloglog_tp_eight_values",
    bam_disc_case(b48e, d48e, f48e, "binomial(link='cloglog')", c(by_extra(b48e, nd28), tp48(b48e))))
# 49. A factor with unused levels. gam and bam call model.frame with drop.unused.levels = TRUE (mgcv.r, bam.r), so a
# stated level with no rows is dropped before the coding: the reference level is the first level that has data, and
# a factor-by smooth gets no copy for an empty level. Section 31's frame with g stated as levels c("e", "a", "b",
# "c", "d"), where "e" and "d" have no rows. p ~ g + s(x, by=g, bs="cr", k=6) as a REML gam and a discrete bam,
# predict on section 31's new data with se; levels_in and xlevels (the levels the fit kept) are recorded.
d49 <- d31; d49$g <- factor(as.character(d31$g), levels = c("e", "a", "b", "c", "d"))
f49 <- "p ~ g + s(x, by=g, bs='cr', k=6)"
m49 <- gam(as.formula(f49), family = binomial(link = "cloglog"), weights = n, data = d49, method = "REML")
put("gam_binomial_cloglog_unused_levels_reml",
    c(gam_case(m49, d49, f49, "binomial(link='cloglog')"), by_extra(m49, nd31),
      list(levels_in = levels(d49$g), xlevels = m49$xlevels$g)))
b49 <- bam(as.formula(f49), family = binomial(link = "cloglog"), weights = n, data = d49, method = "fREML",
           discrete = TRUE)
put("bam_discrete_binomial_cloglog_unused_levels",
    bam_disc_case(b49, d49, f49, "binomial(link='cloglog')",
                  c(by_extra(b49, nd31), list(levels_in = levels(d49$g), xlevels = b49$xlevels$g))))
# 50. The README's usage example (tests/test_readme.py). The data are integer arithmetic exact in doubles, so
# README.md builds the same frame in NumPy without a file: x is a permutation of 0:599 / 60, g cycles a, b, c, and u
# is a multiplicative hash of a quadratic in i, taken mod 2^32 (every product stays below 2^53). Gaussian,
# y ~ s(x, bs="cr", k=10) + s(g, x, bs="sz", k=10, xt=list(bs="cr")), as a REML gam (50a) and a discrete fREML bam
# (50b), each predicted with se at the README's three new rows.
i50 <- 0:599
u50 <- ((i50 * i50 + 3 * i50 + 7) * 2654435761) %% 4294967296 / 4294967296
d50 <- data.frame(x = ((i50 * 37) %% 600) / 60, g = factor(c("a", "b", "c")[i50 %% 3 + 1]))
d50$y <- sin(d50$x) + c(0, 0.4, -0.3)[i50 %% 3 + 1] * cos(d50$x) + (u50 - 0.5)
nd50 <- data.frame(x = c(1, 5, 9), g = factor(c("a", "b", "c")))
f50 <- "y ~ s(x, bs='cr', k=10) + s(g, x, bs='sz', k=10, xt=list(bs='cr'))"
m50 <- gam(as.formula(f50), data = d50, method = "REML")
put("readme_gam_gaussian_sz_reml", c(gam_case(m50, d50, f50, "gaussian"), by_extra(m50, nd50)))
b50 <- bam(as.formula(f50), data = d50, method = "fREML", discrete = TRUE)
put("readme_bam_discrete_gaussian_sz", bam_disc_case(b50, d50, f50, "gaussian", by_extra(b50, nd50)))
# 51. The large-frame benchmark (benchmarks/large_frame.R, docs/PLAN.md "0.2: speed and large data"). 51a: the
# frame's integer codes at the first 2000 rows and the last 2000 of 3e7, so tests/test_benchmarks.py holds
# benchmarks/large_frame.py's frame to R's exactly, up to the largest rung. 51b: the benchmark's own record of the
# exit fit on the 4000-row frame (no times), which the test holds hgam's run of large_frame.py to through compare.py.
source("benchmarks/large_frame.R")
i51 <- c(0:1999, 29998000:29999999)
put("bench_frame_integers", list(i = i51, codes = bench_frame_integers(as.numeric(i51))))
b51 <- bench_fit(bench_frame(4000))
put("bench_large_frame_4000", bench_summary(b51, 4000))
# 52. Xbd (misc.r over discrete.c's Xbd, mgcv 1.9-4), the product X beta from bam(discrete = TRUE)'s compact design:
# the marginal matrices Xd, the per-row index matrix kd, ks (each marginal's index columns), ts and dt (each term's
# first marginal and their number), v and qc (each tensor term's constraint) and lpip (each term's coefficients).
# The inputs come from bam(..., fit = FALSE), whose setup is the fit's own. mgcv:::Xbd is called on them directly.
# 52a: section 14's exit fit b14, which reaches a single matrix, parametric and by-variable tensors (qc = 0) and the
# sz terms' Kronecker sum-to-zero constraint (qc = -1); beta = coef(b14), whose product is b14's linear predictor.
# Also lt (a subset of terms), a two-column beta, and the factor levels (so hgam's dense design is in the same gauge).
# 52b: a small Gaussian fit with a te (Householder constraint, qc = 1), a factor-by s and a factor-by te (three
# marginals); gam.side's constraints on the factor-by te give it a drop (columns of the full design that carry no
# coefficient, so beta has zeros inserted there). With lt as well.
xbd_inputs <- function(G) list(Xd = lapply(G$Xd, unname), kd = unname(G$kd), ks = unname(G$ks), ts = unname(G$ts),
  dt = unname(G$dt), qc = unname(G$qc), v = lapply(G$v, function(x) I(as.numeric(x))),
  lpip = lapply(attr(G$Xd, "lpip"), function(x) I(as.numeric(x))), term_labels = names(G$ts))
xbd_of <- function(G, beta, drop = NULL, lt = NULL)
  mgcv:::Xbd(G$Xd, beta, G$kd, G$ks, G$ts, G$dt, G$v, G$qc, drop = drop, lt = lt)
G52a <- bam(as.formula(f14x), family = binomial(link = "cloglog"), weights = ExposCnt, data = f, knots = my_knots,
            method = "fREML", discrete = TRUE, select = TRUE, fit = FALSE)
stopifnot(is.null(G52a$drop), isTRUE(all.equal(xbd_of(G52a, coef(b14)), unname(b14$linear.predictors))))
beta52a <- unname(coef(b14)); B52a <- cbind(beta52a, seq_along(beta52a) / length(beta52a))
lt52a <- c(4L, 8L, length(G52a$ts)); stopifnot(G52a$qc[8] == -1)
put("xbd_exit_formula", c(xbd_inputs(G52a), list(beta = beta52a, xb = xbd_of(G52a, beta52a),
  lt = lt52a, beta_lt = beta52a[unlist(attr(G52a$Xd, "lpip")[lt52a])], xb_lt = xbd_of(G52a, beta52a, lt = lt52a),
  beta_matrix = B52a, xb_matrix = xbd_of(G52a, B52a),
  levels = list(FaceSize = levels(f$FaceSize), Smoke = levels(f$Smoke)))))
set.seed(52); n52 <- 500
d52 <- data.frame(x = runif(n52), z = runif(n52), fac = factor(sample(c("a", "b", "c"), n52, TRUE)))
d52$y <- sin(3 * d52$x) * cos(2 * d52$z) + as.numeric(d52$fac) / 4 + rnorm(n52, sd = 0.3)
f52 <- y ~ fac + te(x, z, k = c(5, 4)) + s(x, by = fac, k = 6) + te(x, z, by = fac, k = c(4, 4))
b52 <- bam(f52, data = d52, method = "fREML", discrete = TRUE)
G52b <- bam(f52, data = d52, method = "fREML", discrete = TRUE, fit = FALSE)
drop52b <- G52b$drop; lt52b <- c(3L, 6L, length(G52b$ts)); stopifnot(G52b$qc[3] == 1)
stopifnot(length(drop52b) > 0, isTRUE(all.equal(xbd_of(G52b, coef(b52), drop = drop52b), unname(b52$linear.predictors))))
beta52b <- unname(coef(b52)); full52b <- numeric(length(beta52b) + length(drop52b)); full52b[-drop52b] <- beta52b
put("xbd_te_factor_by", c(xbd_inputs(G52b), list(beta = beta52b, drop = drop52b, xb = xbd_of(G52b, beta52b, drop = drop52b),
  lt = lt52b, beta_lt = full52b[unlist(attr(G52b$Xd, "lpip")[lt52b])],
  xb_lt = xbd_of(G52b, beta52b, drop = drop52b, lt = lt52b))))
# 53. XWXd and XWyd (misc.r over discrete.c's XWXd0, XWXd1, XWXijs, Ztb and XWyd, mgcv 1.9-4): X'WX and X'Wy from
# the compact design of section 52, without the n-row model matrix. 53a: on 52a's exit-fit inputs with w = b14's
# final working weights and y = its working response (both recorded), a two-column y, a symmetric subset of terms
# (lt = rt, as gamlss.r passes it; lt alone with rt = NULL stops R with a floating point exception in XWXd1 at mgcv
# 1.9-1, so it is not called), and XWyd over lt. A rectangular lt/rt pair is not recorded: XWXd1's result there
# disagrees with the matching block of mgcv's own full XWXd (lt = 5, rt = 6 by 109% relative at 1.9-1; DEFERRED). 53b: on 52b's inputs (qc = 1, three marginals, mgcv's drop) with
# recorded positive weights and response; XWyd over lt with drop (rebased through lpip).
xwxd_of <- function(G, w, drop = NULL, lt = NULL, rt = NULL)
  mgcv:::XWXd(G$Xd, w, G$kd, G$ks, G$ts, G$dt, G$v, G$qc, drop = drop, lt = lt, rt = rt)
xwyd_of <- function(G, w, y, drop = NULL, lt = NULL)
  mgcv:::XWyd(G$Xd, w, y, G$kd, G$ks, G$ts, G$dt, G$v, G$qc, drop = drop, lt = lt)
w53a <- unname(b14$weights); z53a <- unname(b14$linear.predictors + (b14$y - b14$fitted.values) / b14$family$mu.eta(b14$linear.predictors))
stopifnot(length(w53a) == nrow(G52a$kd), all(w53a > 0), all(is.finite(z53a)), isTRUE(all.equal(w53a,
  unname(b14$prior.weights * b14$family$mu.eta(b14$linear.predictors)^2 / b14$family$variance(b14$fitted.values)))))
Y53a <- cbind(z53a, seq_along(z53a) / length(z53a))
put("xwxd_exit_formula", list(w = w53a, y = z53a, xwx = xwxd_of(G52a, w53a), xwy = xwyd_of(G52a, w53a, z53a),
  y_matrix = Y53a, xwy_matrix = xwyd_of(G52a, w53a, Y53a), lt = lt52a,
  xwx_lt = xwxd_of(G52a, w53a, lt = lt52a, rt = lt52a), xwy_lt = xwyd_of(G52a, w53a, z53a, lt = lt52a)))
w53b <- 0.5 + (seq_len(n52) %% 7) / 7; y53b <- d52$y
put("xwxd_te_factor_by", list(w = w53b, y = y53b, xwx = xwxd_of(G52b, w53b, drop = drop52b),
  xwy = xwyd_of(G52b, w53b, y53b, drop = drop52b), lt = lt52b,
  xwx_lt = xwxd_of(G52b, w53b, lt = lt52b, rt = lt52b), xwy_lt = xwyd_of(G52b, w53b, y53b, drop = drop52b, lt = lt52b)))
# 54. The penalties of section 14's discrete fit, as gam.setup builds them on discrete.mf's padded frame mf0 (bam.r):
# each smooth's S matrices after its constraint and scale.penalty (with select = TRUE the null-space penalty is the
# last), and its 1-based coefficient range. The scale.penalty step of a ti term depends on which rows the basis is
# evaluated at, so building it on the data rows instead moves that term's penalties by 1.7% (0.2 slice 3c, step 1b).
put("bam_discrete_exit_penalties", list(smooths = lapply(G52a$smooth, function(s) list(label = s$label,
  first = s$first.para, last = s$last.para, S = lapply(s$S, unname)))))
# 55. R's link functions at the extremes (stats::make.link and family.c, which every mgcv family uses unchanged),
# and the whole-year benchmark frame. 55a: linkinv and mu.eta of the logit, cloglog and log links on an eta grid
# that reaches past every clamp (logit's +-30, cloglog's mu in [eps, 1 - eps] and eta capped at 700, log's eps
# floor). 55b: section 51's frame at n = 2e4 with AttdAge and PolYear floored to whole years, as real experience
# data hold them, fitted as section 51 fits it. Without R's bounds on mu, hgam's fit stopped there with a non-finite
# deviance (mu = 1 exactly in 13 rows at an early P-IRLS step) while mgcv converges (0.2, 2026-12-05).
eta55 <- c(-1000, -800, -745, -700, -100, -40, -37, -30.5, -30, -29.5, -20, -9, -3, -1, -0.1, 0, 0.1, 1, 2, 3, 3.5,
           3.6, 4, 5, 10, 29.5, 30, 30.5, 37, 40, 100, 700, 701, 800, 1000)
links55 <- list(logit = make.link("logit"), cloglog = make.link("cloglog"), log = make.link("log"))
# g''/g' as gam.fit3's observed-information weight forms it: d2link(mu) * mu.eta(eta), d2link from fix.family.link.
fam55 <- list(logit = binomial(), cloglog = binomial(link = "cloglog"), log = poisson())
put("family_links_extremes", list(eta = eta55, links = setNames(lapply(names(links55), function(nm) {
  l <- links55[[nm]]; mu <- l$linkinv(eta55); me <- l$mu.eta(eta55)
  list(linkinv = mu, mu_eta = me, g2_over_g1 = fix.family.link(fam55[[nm]])$d2link(mu) * me) }), names(links55))))
d55 <- bench_frame(20000, whole_years = TRUE)
b55 <- bench_fit(d55)
stopifnot(isTRUE(b55$converged))
put("bench_whole_years_20000", bench_summary(b55, 20000))
# 55c. Sl.fitChol's factor of a singular penalised Hessian (fast-REML.r): chol(A, pivot = TRUE) and mgcv's Rrank on
# a 7 x 7 positive semi-definite matrix of rank 5 built from integers (two columns are sums of others), so R and
# hgam build the same A exactly.
B55 <- outer(1:9, 1:7, function(i, j) ((i * 7 + j * 3 + i * j) %% 11) - 5)
B55[, 6] <- B55[, 1] + B55[, 2]; B55[, 7] <- B55[, 3] - B55[, 4]
A55 <- crossprod(B55)
R55 <- suppressWarnings(chol(A55, pivot = TRUE))
put("pivoted_chol_rank_deficient", list(a = A55, r = unclass(R55)[, , drop = FALSE], pivot = attr(R55, "pivot"),
  lapack_rank = attr(R55, "rank"), rrank = mgcv:::Rrank(R55), rank = min(attr(R55, "rank"), mgcv:::Rrank(R55))))
# 56. diagXVXd (misc.r's workXVXd over discrete.c's diagXVXt, mgcv 1.9-4): diag(X V X') from the compact design of
# section 52, without the n-row model matrix; predict.bamd takes the standard errors of the linear predictor from it
# (bam.r). 56a: section 52a's exit-fit design with V = vcov(b14) (b14's Vp), so sqrt of the result is the se of b14's
# linear predictor; a symmetric term subset (lt = rt = section 52's lt, as predict.bamd's per-term se passes it) and
# a rectangular pair (lt and rt differ, rows (X_lt V_lt,rt) * X_rt summed). 56b: section 52b's design (qc = 1, three
# marginals, mgcv's drop: V is padded with zero rows and columns there) with V = vcov(b52), and with lt = rt.
diagxvxd_of <- function(G, V, drop = NULL, lt = NULL, rt = NULL)
  mgcv:::diagXVXd(G$Xd, V, G$kd, G$ks, G$ts, G$dt, G$v, G$qc, drop = drop, lt = lt, rt = rt)
V56a <- unname(vcov(b14)); rt56a <- c(8L, 4L, 2L)
d56a <- diagxvxd_of(G52a, V56a)
stopifnot(length(d56a) == nrow(G52a$kd), all(d56a > 0))
put("diagxvxd_exit_formula", list(V = V56a, diag = d56a, lt = lt52a, diag_lt = diagxvxd_of(G52a, V56a, lt = lt52a),
  rt = rt56a, diag_lt_rt = diagxvxd_of(G52a, V56a, lt = lt52a, rt = rt56a)))
V56b <- unname(vcov(b52))
put("diagxvxd_te_factor_by", list(V = V56b, diag = diagxvxd_of(G52b, V56b, drop = drop52b), lt = lt52b,
  diag_lt = diagxvxd_of(G52b, V56b, drop = drop52b, lt = lt52b)))
# 57. benchmarks/compare_private.R, mgcv's side of the private-frame comparison (docs/PLAN.md 0.2, slice 8): section
# 51's 4000-row frame written to a CSV and read back by private_read, which codes the factors with levels in C-locale
# order (FaceSize's become High, Low), then fitted and recorded as section 51b is. The test holds
# benchmarks/compare_private.py's reader and fit of the same frame, written by Python, to this record through
# compare.py.
source("benchmarks/compare_private.R")
f57 <- tempfile(fileext = ".csv")
write.csv(bench_frame(4000), f57, row.names = FALSE)
d57 <- private_read(f57)
stopifnot(identical(levels(d57$FaceSize), c("High", "Low")), identical(levels(d57$Smoke), c("NS", "S")))
b57 <- bench_fit(d57)
stopifnot(isTRUE(b57$converged))
put("bench_private_csv_4000", c(bench_summary(b57, 4000),
  list(levels = lapply(d57[private_factors], levels))))
# private_read refuses what compare_private.py's read_csv refuses (NaN, Inf, a short row, a row of empty cells, a
# line of spaces) and skips empty lines.
refused57 <- function(rows) {
  f <- tempfile(fileext = ".csv")
  writeLines(c("AttdAge,PolYear,StudyYear_C,ExposCnt,DthCnt,FaceSize,Smoke", rows), f)
  inherits(try(private_read(f), silent = TRUE), "try-error")
}
stopifnot(refused57("1,2,0.5,100,NaN,Low,NS"), refused57("1,2,0.5,Inf,0,Low,NS"), refused57("1,2,0.5,100,0,Low"),
  refused57(c(",,,,,,", "1,2,0.5,100,0,Low,NS")), refused57(c("  ", "1,2,0.5,100,0,Low,NS")),
  !refused57(c("", "1,2,0.5,100,0,Low,NS", "", "")))
# 58. The production-shaped benchmark (benchmarks/production_frame.R, docs/PLAN.md "0.3", slice 1). 58a: the frame's
# integer codes at the first 2000 rows and the last 1000 of 9e6 (the full-size rung), and at 500 rows with 7
# companies and 30 treaties, so tests/test_production_frame.py holds production_frame.py's frame to R's exactly;
# with the first 20 rows of every column. 58b: mgcv's record of the production fit at 10^5 (no times), scale fixed.
# 58c: two gaps of PLAN 0.3's table, measured: cr ignores m (smoothCon's X and S, and a fit's eta, equal with and
# without m = 1), and an ordered by gives one difference smooth labelled s(age):Smoke_oS.
source("benchmarks/production_frame.R")
i58 <- c(0:1999, 8999000:8999999)
put("production_frame_integers", list(i = i58, codes = prod_frame_integers(as.numeric(i58)),
  small = list(companies = 7, treaties = 30, codes = prod_frame_integers(as.numeric(0:499), 7, 30)),
  head = lapply(prod_frame(20), function(col) if (is.factor(col)) as.character(col) else col)))
b58 <- prod_fit(prod_frame(1e5))
stopifnot(isTRUE(b58$converged), !b58$scale.estimated)
s58 <- summary(b58)
put("production_frame_1e5", c(bench_summary(b58, 1e5),
  list(scale = b58$scale, scale_estimated = b58$scale.estimated, formula = paste(deparse(prod_formula), collapse = ""),
       disp_grain = disp_grain, companies = 100, treaties = 1000,
       # slice 9, third step: summary.gam's tables. Every smooth is fully penalised (select = TRUE), so each row is
       # reTest's, with the re terms other than itself treated as random (recov's re branch). xwx_rank: the rank
       # chol(X'WX, pivot = TRUE) reports, below p because company_treaty is nested in company (section 72).
       random = unname(sapply(b58$smooth, function(s) isTRUE(s$random))), xwx_rank = attr(b58$R, "rank"),
       # whether this R's chol(pivot = TRUE) zeroes the rows dpstrf leaves unfactored (section 72c's rank-3 case)
       chol_zeroes_trailing = all(suppressWarnings(chol(crossprod(matrix(c(3, 1, 4, 2, 6, 5, 9, 7, 9, 8, 4, 6, 3, 3, 8,
         9, 5, 0), 3)), pivot = TRUE))[4:6, ] == 0),
       s_names = rownames(s58$s.table), s_columns = colnames(s58$s.table), s_table = unname(s58$s.table),
       p_table = list(names = rownames(s58$p.table), columns = colnames(s58$p.table),
                      estimate = unname(s58$p.table[, 1]), se = unname(s58$p.table[, 2])))))
d58 <- prod_frame(1e4, 10, 100)
sm58 <- function(...) smoothCon(s(age, bs = "cr", ...), d58, absorb.cons = TRUE)[[1]]
cr_m <- sm58(m = 1); cr_0 <- sm58()
f58 <- deaths ~ Smoke + s(age, bs = "cr") + s(age, by = Smoke_o, bs = "cr", m = 1) + s(duration, bs = "cr") +
  offset(log_exposure_adj)
g_m <- prod_fit(d58, f58)
g_0 <- prod_fit(d58, deaths ~ Smoke + s(age, bs = "cr") + s(age, by = Smoke_o, bs = "cr") + s(duration, bs = "cr") +
  offset(log_exposure_adj))
put("production_gaps", list(
  cr_m = list(X_diff = max(abs(cr_m$X - cr_0$X)), S_diff = max(abs(cr_m$S[[1]] - cr_0$S[[1]])),
              eta_diff = max(abs(g_m$linear.predictors - g_0$linear.predictors))),
  ordered_by = list(labels = sapply(g_m$smooth, function(s) s$label),
                    term_coef = sapply(g_m$smooth, function(s) s$last.para - s$first.para + 1))))
# 59. Two re terms in bam(discrete = TRUE)'s compact design (docs/PLAN.md 0.3, slice 2): a one-variable re has dim 1,
# so bam's tensor.possible marking leaves it a plain smooth and its marginal is G$X[1:nr, first.para:last.para], the
# level indicator (bam.r, "not a tensor smooth"), qc = 0. Section 58's production frame at 10^4 rows with 10
# companies and 100 treaties, a quasipoisson fit with the offset. Records bam(..., fit = FALSE)'s Xd, kd, ks, ts, dt,
# v, qc and lpip (section 52's xbd_inputs); Xbd at the fit's coefficients; XWXd and XWyd at the fit's final working
# weights and response; and the fit's key results (section 51's bench_summary at every row).
f59 <- deaths ~ Smoke + s(age, bs = "cr") + s(company, bs = "re") + s(company_treaty, bs = "re") +
  offset(log_exposure_adj)
d59 <- prod_frame(1e4, 10, 100)
b59 <- bam(f59, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE)
G59 <- bam(f59, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE, fit = FALSE)
stopifnot(isTRUE(b59$converged), is.null(G59$drop), all(G59$qc == 0))
w59 <- unname(b59$weights)
z59 <- unname(b59$linear.predictors - b59$offset + (b59$y - b59$fitted.values) / b59$family$mu.eta(b59$linear.predictors))
stopifnot(isTRUE(all.equal(xbd_of(G59, coef(b59)) + d59$log_exposure_adj, unname(b59$linear.predictors))))
put("bam_discrete_two_re", c(xbd_inputs(G59), list(n = 1e4, companies = 10, treaties = 100,
  beta = unname(coef(b59)), xb = xbd_of(G59, coef(b59)), w = w59, z = z59, xwx = xwxd_of(G59, w59),
  xwy = xwyd_of(G59, w59, z59)),
  list(fit = c(bench_summary(b59, 1e4), list(scale = b59$scale, edf_total = sum(b59$edf))))))
# 60. predict.bamd on new data from section 59's fit (docs/PLAN.md 0.3, slice 2, third step): rows 10001 to 12000 of
# the same production frame (10 companies, 100 treaties), so new covariate values over the levels the fit saw. Each re
# marginal on newdata is PredictMat's model.matrix(~ g - 1) at newdata's own levels (discrete.mf, full = TRUE).
nd60 <- prod_frame(12000, 10, 100)[10001:12000, ]
p60 <- predict(b59, newdata = nd60, se.fit = TRUE)
stopifnot(all(is.finite(p60$fit)), all(p60$se.fit > 0))
put("bam_discrete_two_re_predict", list(first_row = 10000, n = 2000, companies = 10, treaties = 100,
  eta = as.numeric(p60$fit), se = as.numeric(p60$se.fit)))
# 61. A numeric by on re (docs/PLAN.md 0.3, slice 3, first step): smoothCon's numeric-by branch (smooth.r) multiplies
# the level indicator's rows by the by values and labels the term s(company):prefWO; re has no constraint to drop
# and its penalty is untouched. Section 59's frame (10^4 rows, 10 companies, 100 treaties). 61a: smoothCon's X, S and
# C. 61b: a REML gam and its predict on rows 10001 to 12000. 61c: bam(discrete = TRUE)'s compact design (the by
# column is the block's first marginal, the indicator its second: dt 2), X'WX at the fit's weights, and the fit.
f61 <- deaths ~ Smoke + s(age, bs = "cr") + s(company, bs = "re") + s(company, bs = "re", by = prefWO) +
  offset(log_exposure_adj)
d61 <- prod_frame(1e4, 10, 100)
sm61 <- smoothCon(s(company, bs = "re", by = prefWO), d61, absorb.cons = TRUE)[[1]]
stopifnot(sm61$label == "s(company):prefWO", nrow(sm61$C) == 0)
g61 <- gam(f61, family = quasipoisson, data = d61, method = "REML")
stopifnot(isTRUE(g61$converged))
nd61 <- prod_frame(12000, 10, 100)[10001:12000, ]
p61 <- predict(g61, newdata = nd61, se.fit = TRUE)
b61 <- bam(f61, family = quasipoisson, data = d61, method = "fREML", discrete = TRUE)
G61 <- bam(f61, family = quasipoisson, data = d61, method = "fREML", discrete = TRUE, fit = FALSE)
stopifnot(isTRUE(b61$converged), is.null(G61$drop), all(G61$qc == 0))
w61 <- unname(b61$weights)
z61 <- unname(b61$linear.predictors - b61$offset + (b61$y - b61$fitted.values) / b61$family$mu.eta(b61$linear.predictors))
put("re_numeric_by", c(xbd_inputs(G61), list(n = 1e4, companies = 10, treaties = 100,
  X = unname(sm61$X), S = unname(sm61$S[[1]]), label = sm61$label, C_rows = nrow(sm61$C),
  gam = c(bench_summary(g61, 1e4), list(scale = g61$scale)),
  predict = list(first_row = 10000, n = 2000, eta = as.numeric(p61$fit), se = as.numeric(p61$se.fit)),
  beta = unname(coef(b61)), xb = xbd_of(G61, coef(b61)), w = w61, xwx = xwxd_of(G61, w61),
  xwy = xwyd_of(G61, w61, z61),
  bam = c(bench_summary(b61, 1e4), list(scale = b61$scale)))))
# 62. predict.bamd on new data from section 61's discrete fit (docs/PLAN.md 0.3, slice 3, second step): rows 10001 to
# 12000 of the same frame (nd61). The by block's marginals on newdata are the by column (discrete.mf, full = TRUE)
# and PredictMat's unscaled indicator (apply.by = FALSE), as in the fit.
p62 <- predict(b61, newdata = nd61, se.fit = TRUE)
stopifnot(all(is.finite(p62$fit)), all(p62$se.fit > 0))
put("re_numeric_by_predict", list(first_row = 10000, n = 2000, companies = 10, treaties = 100,
  eta = as.numeric(p62$fit), se = as.numeric(p62$se.fit)))
# 63. Numeric parametric terms (docs/PLAN.md 0.3, slice 4, first step): a bare numeric column is its own unpenalised
# column of the parametric model matrix, the value itself (model.matrix in gam.setup, mgcv.r). Terms of one order keep
# the formula's order, so the numeric columns interleave with the factor's as written. Section 59's frame (10^4 rows,
# 10 companies, 100 treaties), a REML quasipoisson gam with the three Pfd_* columns, a cr and a re; its coefficient
# names, the parametric table (summary.gam's p.table), the key results, and predict on rows 10001 to 12000.
f63 <- deaths ~ Pfd_NTelite_Eff + Smoke + Pfd_NTpref_Eff + Pfd_TBpref_Eff + s(age, bs = "cr") + s(company, bs = "re") +
  offset(log_exposure_adj)
d63 <- prod_frame(1e4, 10, 100)
g63 <- gam(f63, family = quasipoisson, data = d63, method = "REML")
stopifnot(isTRUE(g63$converged), g63$nsdf == 5)
pt63 <- summary(g63)$p.table
nd63 <- prod_frame(12000, 10, 100)[10001:12000, ]
p63 <- predict(g63, newdata = nd63, se.fit = TRUE)
put("numeric_parametric", list(n = 1e4, companies = 10, treaties = 100,
  names = names(coef(g63))[1:g63$nsdf], X_para = unname(model.matrix(g63)[1:20, 1:g63$nsdf]),
  p_table = list(estimate = unname(pt63[, 1]), se = unname(pt63[, 2]), t = unname(pt63[, 3])),
  coef = unname(coef(g63)),
  gam = c(bench_summary(g63, 1e4), list(scale = g63$scale)),
  predict = list(first_row = 10000, n = 2000, eta = as.numeric(p63$fit), se = as.numeric(p63$se.fit))))
# 63b. Term order (R's terms: main effects in written order, numeric or factor, then interactions): an interaction
# written before a main effect. A small seeded Poisson gam; the parametric names and model matrix rows.
set.seed(63); n <- 200
d63b <- data.frame(A = factor(c("a", "b")[sample(2, n, TRUE)]), B = factor(c("p", "q", "r")[sample(3, n, TRUE)]),
                   x = rnorm(n), z = runif(n))
d63b$y <- rpois(n, exp(0.3 * d63b$x + 0.5 * d63b$z))
g63b <- gam(y ~ A + A:B + x + B + s(z, bs = "cr", k = 5), family = poisson, data = d63b, method = "REML")
put("numeric_parametric_order", list(data = list(A = as.character(d63b$A), B = as.character(d63b$B), x = d63b$x,
  z = d63b$z, y = d63b$y), names = names(coef(g63b))[1:g63b$nsdf],
  X_para = unname(model.matrix(g63b)[, 1:g63b$nsdf]), eta = unname(g63b$linear.predictors)))
# 64. Numeric parametric terms in bam(discrete = TRUE)'s compact design (docs/PLAN.md 0.3, slice 4, second step):
# discrete.mf compresses each numeric column of the parametric frame alone (compress.df(mfp[i], m = mi), bam.r) and
# terms2tensor makes it one margin, model.matrix(~ x)[, -1] on mf0 (dt 1, qc 0). Section 63's formula and frame.
# Records bam(..., fit = FALSE)'s compact design, Xbd at the fit's coefficients, XWXd and XWyd at the fit's weights,
# the fit's key results, and predict.bamd on rows 10001 to 12000 (nd63).
b64 <- bam(f63, family = quasipoisson, data = d63, method = "fREML", discrete = TRUE)
G64 <- bam(f63, family = quasipoisson, data = d63, method = "fREML", discrete = TRUE, fit = FALSE)
stopifnot(isTRUE(b64$converged), is.null(G64$drop), all(G64$qc == 0))
w64 <- unname(b64$weights)
z64 <- unname(b64$linear.predictors - b64$offset + (b64$y - b64$fitted.values) / b64$family$mu.eta(b64$linear.predictors))
stopifnot(isTRUE(all.equal(xbd_of(G64, coef(b64)) + d63$log_exposure_adj, unname(b64$linear.predictors))))
p64 <- predict(b64, newdata = nd63, se.fit = TRUE)
put("numeric_parametric_discrete", c(xbd_inputs(G64), list(n = 1e4, companies = 10, treaties = 100,
  beta = unname(coef(b64)), xb = xbd_of(G64, coef(b64)), w = w64, xwx = xwxd_of(G64, w64), xwy = xwyd_of(G64, w64, z64),
  bam = c(bench_summary(b64, 1e4), list(scale = b64$scale)),
  predict = list(first_row = 10000, n = 2000, eta = as.numeric(p64$fit), se = as.numeric(p64$se.fit)))))
# 65. m on cr (docs/PLAN.md 0.3, slice 5, first step; ADR 0003): smooth.construct.cr.smooth.spec (smooth.r) never
# reads object$p.order, so m changes nothing on a cr smooth. Section 59's frame (10^4 rows, 10 companies, 100
# treaties), the production fit's settings (bam, fREML, discrete, select, quasipoisson, the offset): the key results
# with m = 1 on s(age) and m = c(3, 2) on s(duration), and the largest differences from the same fit without m
# (coefficients, eta, smoothing parameters), which must be 0.
f65 <- deaths ~ Smoke + s(age, bs = "cr", m = 1) + s(duration, bs = "cr", m = c(3, 2)) + offset(log_exposure_adj)
f65_0 <- deaths ~ Smoke + s(age, bs = "cr") + s(duration, bs = "cr") + offset(log_exposure_adj)
b65 <- bam(f65, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE, select = TRUE)
b65_0 <- bam(f65_0, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE, select = TRUE)
stopifnot(isTRUE(b65$converged), b65$smooth[[1]]$p.order == 1, identical(b65$smooth[[2]]$p.order, c(3, 2)))
put("cr_m", list(n = 1e4, companies = 10, treaties = 100,
  bam = c(bench_summary(b65, 1e4), list(scale = b65$scale)),
  diff_without_m = list(coef = max(abs(coef(b65) - coef(b65_0))),
                        eta = max(abs(b65$linear.predictors - b65_0$linear.predictors)),
                        sp = max(abs(b65$sp - b65_0$sp)))))
# 66. An ordered factor by (docs/PLAN.md 0.3, slice 5, second step; ADR 0004): smoothCon's factor-by branch (smooth.r)
# makes no smooth for an ordered by's first level ("if (is.ordered(by)&&length(lev)>1) lev <- lev[-1]"), so
# s(age, by = Smoke_o) is one smooth, s(age):Smoke_oS, with its sum-to-zero constraint, beside the bare s(age). Section
# 59's frame (10^4 rows, 10 companies, 100 treaties): a REML poisson gam and a discrete fREML quasipoisson bam (the
# production path) of the same formula; the key results and predict on rows 10001 to 12000 (nd63) for each. The gam is
# poisson because a quasipoisson REML gam of this formula sits on a flat ridge in the by smooth's sp, where hgam's
# newton stopped early (its quasipoisson score.scale was not mgcv's; section 67 holds the quasipoisson gam).
f66 <- deaths ~ Smoke + s(age, bs = "cr") + s(age, by = Smoke_o, bs = "cr", m = 1) + s(duration, bs = "cr") +
  offset(log_exposure_adj)
stopifnot(is.ordered(d59$Smoke_o), identical(levels(d59$Smoke_o), c("NS", "S")))
g66 <- gam(f66, family = poisson, data = d59, method = "REML")
b66 <- bam(f66, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE)
stopifnot(isTRUE(g66$converged), isTRUE(b66$converged), length(g66$smooth) == 3, g66$smooth[[2]]$by.level == "S")
pg66 <- predict(g66, newdata = nd63, se.fit = TRUE)
pb66 <- predict(b66, newdata = nd63, se.fit = TRUE)
put("ordered_by", list(n = 1e4, companies = 10, treaties = 100,
  term_coef = sapply(g66$smooth, function(s) s$last.para - s$first.para + 1),
  gam = c(bench_summary(g66, 1e4), list(scale = g66$scale)),
  gam_predict = list(first_row = 10000, n = 2000, eta = as.numeric(pg66$fit), se = as.numeric(pg66$se.fit)),
  bam = c(bench_summary(b66, 1e4), list(scale = b66$scale)),
  bam_predict = list(first_row = 10000, n = 2000, eta = as.numeric(pb66$fit), se = as.numeric(pb66$se.fit))))
# 67. Section 66's formula as a REML quasipoisson gam (docs/PLAN.md 0.3, quasipoisson score.scale): newton's stopping
# scale is abs(log(scale.est)) + abs(score) with the scale-unknown REML of gam.fit3 (gam.fit3.r), whose ls for a quasi
# family is fix.family.ls's extended quasi-likelihood. The by smooth's sp sits on a flat ridge, so the fit depends on
# newton stopping where mgcv's does. Key results, predict on nd63, gcv.ubre (mgcv's REML score) and the scale.
g67 <- gam(f66, family = quasipoisson, data = d59, method = "REML")
stopifnot(isTRUE(g67$converged), length(g67$smooth) == 3)
pg67 <- predict(g67, newdata = nd63, se.fit = TRUE)
put("ordered_by_quasipoisson_reml", list(n = 1e4, companies = 10, treaties = 100,
  gam = c(bench_summary(g67, 1e4), list(scale = g67$scale, reml = as.numeric(g67$gcv.ubre),
          outer_iter = g67$outer.info$iter)),
  gam_predict = list(first_row = 10000, n = 2000, eta = as.numeric(pg67$fit), se = as.numeric(pg67$se.fit))))
# 68. A fixed scale (docs/PLAN.md 0.3, slice 6, first step; gap 4): bam(..., scale = 1.25) for quasipoisson. bam sets
# scale <- 1.25 (> 0), fix.family.var gives quasipoisson family$scale = -1, so bgam.fitd (bam.r) keeps it: log.phi <-
# log(scale), Sl.fitChol(..., phi.fixed = TRUE), Vp = PP * scale, scale.estimated FALSE, and summary.gam's p.table
# uses z and pnorm. Section 66's formula on section 59's frame (10^4 rows), discrete fREML; key results, the Vp
# diagonal, p.table and predict on nd63. The scale 1.25 is the production fit's DISP_GRAIN.
b68 <- bam(f66, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE, scale = 1.25)
stopifnot(isTRUE(b68$converged), !b68$scale.estimated, b68$scale == 1.25, b68$sig2 == 1.25)
pb68 <- predict(b68, newdata = nd63, se.fit = TRUE)
pt68 <- summary(b68)$p.table
put("bam_discrete_fixed_scale", list(n = 1e4, companies = 10, treaties = 100, scale_arg = 1.25,
  bam = c(bench_summary(b68, 1e4), list(scale = b68$scale, sig2 = b68$sig2, scale_estimated = b68$scale.estimated,
          vp_diag = as.numeric(diag(b68$Vp)), coef = as.numeric(coef(b68)))),
  p_table = list(names = rownames(pt68), estimate = as.numeric(pt68[, 1]), se = as.numeric(pt68[, 2]),
                 z = as.numeric(pt68[, 3]), p = as.numeric(pt68[, 4]), columns = colnames(pt68)),
  bam_predict = list(first_row = 10000, n = 2000, eta = as.numeric(pb68$fit), se = as.numeric(pb68$se.fit)),
  select = local({
    # 68b (PR #120 review): with select = TRUE every smooth is fully penalised, so summary.gam sends each to reTest
    # whatever est.disp is; reTest divides by b$sig2 = 1.25 and uses Ve = F %*% Vp (bam.r) and psum.chisq(stat, ev)
    # because scale.estimated is FALSE.
    f68b <- deaths ~ s(age, bs = "cr") + s(duration, bs = "cr") + offset(log_exposure_adj)
    b68b <- bam(f68b, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE, select = TRUE,
                scale = 1.25)
    stopifnot(isTRUE(b68b$converged), !b68b$scale.estimated)
    st68b <- summary(b68b)$s.table
    c(bench_summary(b68b, 1e4), list(scale = b68b$scale, s_names = rownames(st68b), s_table = unname(st68b),
      s_columns = colnames(st68b)))
  })))
# 69. An offset beside prior weights in a discrete bam (docs/PLAN.md 0.3, slice 7; gap 7). bam builds the parametric
# frame with model.frame(gp$pf, weights =, offset =): interpret.gam puts a formula offset last in gp$pf, so pmf.names is
# (response, parametric variables, "offset(x)", "(weights)"); an offset= argument follows "(weights)" as "(offset)"
# (match.call orders bam's formals). discrete.mf compresses those columns last either way, after every smooth's and
# parametric variable's, so the order changes only their own rows of mf0, which the fit never reads: 69a and 69b give
# the same fit (eta difference recorded, 0). predict.gam / predict.bamd add a formula offset and ignore an offset=
# argument. Section 59's frame (10^4 rows), weights = exposure_adj, quasipoisson, discrete fREML, scale = 1.25 as the
# production fit fixes it; key results, p.table and predict on nd63 for each.
f69a <- deaths ~ Smoke + Pfd_NTelite_Eff + s(age, bs = "cr") + s(company, bs = "re") + offset(log_exposure_adj)
f69b <- deaths ~ Smoke + Pfd_NTelite_Eff + s(age, bs = "cr") + s(company, bs = "re")
b69a <- bam(f69a, family = quasipoisson, data = d59, weights = exposure_adj, method = "fREML", discrete = TRUE,
            scale = 1.25)
b69b <- bam(f69b, family = quasipoisson, data = d59, weights = exposure_adj, offset = log_exposure_adj,
            method = "fREML", discrete = TRUE, scale = 1.25)
stopifnot(isTRUE(b69a$converged), isTRUE(b69b$converged),
  identical(b69a$dinfo$pmf.names, c("deaths", "Smoke", "Pfd_NTelite_Eff", "offset(log_exposure_adj)", "(weights)")),
  identical(b69b$dinfo$pmf.names, c("deaths", "Smoke", "Pfd_NTelite_Eff", "(weights)", "(offset)")),
  isTRUE(all.equal(unname(b69a$prior.weights), d59$exposure_adj)))
fit69 <- function(b) {
  p <- predict(b, newdata = nd63, se.fit = TRUE); pt <- summary(b)$p.table
  c(bench_summary(b, 1e4), list(scale = b$scale, pmf_names = b$dinfo$pmf.names,
    p_table = list(names = rownames(pt), estimate = as.numeric(pt[, 1]), se = as.numeric(pt[, 2])),
    predict = list(first_row = 10000, n = 2000, eta = as.numeric(p$fit), se = as.numeric(p$se.fit))))
}
# 69c: predict.gam ignores gam's offset= too: a REML poisson gam with offset = log_exposure_adj, predict on nd63.
g69 <- gam(deaths ~ s(age, bs = "cr"), family = poisson, data = d59, offset = log_exposure_adj, method = "REML")
stopifnot(isTRUE(g69$converged))
pg69 <- predict(g69, newdata = nd63, se.fit = TRUE)
put("bam_discrete_offset_weights", list(n = 1e4, companies = 10, treaties = 100, scale_arg = 1.25,
  formula_offset = fit69(b69a), argument_offset = fit69(b69b),
  eta_diff = max(abs(b69a$linear.predictors - b69b$linear.predictors)),
  gam_argument_offset = c(bench_summary(g69, 1e4),
    list(predict = list(first_row = 10000, n = 2000, eta = as.numeric(pg69$fit), se = as.numeric(pg69$se.fit))))))
# 70. select = TRUE with a bare smooth beside a two-level factor by, in a discrete bam (docs/PLAN.md 0.3, slice 8; gap
# 5). ADR-258 refused it after hgam's earlier REML outer search missed mgcv in 17 of 120 draws; the discrete path now
# runs bgam.fitd. 20 draws, each a 5000-row window of the production frame (prod_frame(1e5, 10, 100), rows
# (i - 1) * 5000 + 1 to i * 5000), with the production formula's smooth structure, quasipoisson, the offset, weights =
# exposure_adj, discrete fREML, scale = 1.25: 70a the ordered by Smoke_o (as production), 70b the unordered Smoke. Per
# draw the key results at every 25th row (eta, se at the binned covariates, per-term edf, labels, sp).
d70 <- prod_frame(1e5, 10, 100)
draws70 <- function(by, k = NULL) {  # k: NULL (mgcv's default 10), or c(age, age by, duration, duration by) (70c)
  kk <- if (is.null(k)) rep("", 4) else paste0(", k = ", rep_len(k, 4))
  f <- as.formula(paste0("deaths ~ Smoke + s(age, bs = 'cr'", kk[1], ") + s(age, by = ", by, ", bs = 'cr', m = 1",
                         kk[2], ") + s(duration, bs = 'cr'", kk[3], ") + s(duration, by = ", by, ", bs = 'cr', m = 1",
                         kk[4], ") + offset(log_exposure_adj)"))
  lapply(1:20, function(i) {
    d <- d70[((i - 1) * 5000 + 1):(i * 5000), ]
    b <- bam(f, family = quasipoisson, data = d, weights = exposure_adj, method = "fREML", discrete = TRUE,
             select = TRUE, scale = 1.25)
    stopifnot(isTRUE(b$converged))
    rows <- seq(1, 5000, by = 25)
    list(first_row = (i - 1) * 5000, labels = sapply(b$smooth, function(s) s$label), n_coef = length(coef(b)),
         rank = b$rank, edf = bench_edf(b), sp = unname(b$sp), rows = rows,
         eta = unname(b$linear.predictors[rows]), se = as.numeric(predict(b, se.fit = TRUE)$se.fit)[rows])
  })
}
put("select_factor_by_draws", list(window = 5000, companies = 10, treaties = 100, scale_arg = 1.25,
  ordered = draws70("Smoke_o"), unordered = draws70("Smoke")))
# 70c. Section 70's draws over a grid (docs/PLAN.md 0.4.0, first item, widened by Jonathan on 2026-12-21): k = 5 to 20
# on all four smooths, with mgcv's default knots and with supplied knots placed four ways (even; uneven and denser:
# dense at the low end; quantile), for quasipoisson/log (as section 70: offset, weights = exposure_adj, scale = 1.25;
# and with the scale estimated, default knots) and quasibinomial/logit (deaths / lives, weights = lives with lives =
# 100 * exposure_adj, no offset, scale estimated), ordered and unordered by. Supplied knots are a variable's unique
# values at indices spaced as seq(0, 1)^p (p = 1 even, p = 2 uneven, p = 3 denser; kept strictly increasing), or its
# quantiles (falling back to even if two coincide); one knot vector per variable, as bam's knots argument takes it.
# Plus four quasipoisson settings with the bare and by smooths, or the two covariates, at different k (9 and 11).
# Same 20 windows as section 70. (PR #134 review: the estimated scale and the denser placement were added.) Per draw: eta and se at every 250th
# row, per-term edf, sp and the knots used; labels once per setting. One fixture per family, 10 significant digits
# (the gates are 1e-3 on eta and 1% on se), to keep the files small.
d70c <- d70; d70c$lives <- round(100 * d70c$exposure_adj)
pick70c <- function(u, k, p) {
  U <- length(u); idx <- round(1 + (U - 1) * seq(0, 1, length = k)^p)
  for (j in 2:k) idx[j] <- max(idx[j], idx[j - 1] + 1)
  idx[k] <- U; for (j in (k - 1):1) idx[j] <- min(idx[j], idx[j + 1] - 1)
  u[idx]
}
knots70c <- function(d, k, place) {
  if (place == "default") return(NULL)
  lapply(list(age = d$age, duration = d$duration), function(x) {
    u <- sort(unique(x))
    switch(place, even = pick70c(u, k, 1), uneven = pick70c(u, k, 2), denser = pick70c(u, k, 3),
           quantile = { q <- unname(quantile(x, seq(0, 1, length = k))); if (anyDuplicated(q)) pick70c(u, k, 1) else q })
  })
}
draw70c <- function(family, by, k, place, i, scale = 1.25) {
  k <- rep_len(k, 4)
  d <- d70c[((i - 1) * 5000 + 1):(i * 5000), ]
  rhs <- paste0("Smoke + s(age, bs = 'cr', k = ", k[1], ") + s(age, by = ", by, ", bs = 'cr', m = 1, k = ", k[2],
                ") + s(duration, bs = 'cr', k = ", k[3], ") + s(duration, by = ", by, ", bs = 'cr', m = 1, k = ", k[4], ")")
  kn <- knots70c(d, k[1], place)
  b <- if (family == "quasipoisson") {
    bam(as.formula(paste("deaths ~", rhs, "+ offset(log_exposure_adj)")), family = quasipoisson, data = d,
        weights = exposure_adj, knots = kn, method = "fREML", discrete = TRUE, select = TRUE, scale = scale)
  } else {
    bam(as.formula(paste("deaths / lives ~", rhs)), family = quasibinomial, data = d, weights = lives, knots = kn,
        method = "fREML", discrete = TRUE, select = TRUE)
  }
  rows <- seq(1, 5000, by = 250)
  list(converged = isTRUE(b$converged), knots = kn, n_coef = length(coef(b)), rank = b$rank, edf = bench_edf(b),
       sp = unname(b$sp), eta = unname(b$linear.predictors[rows]), se = as.numeric(predict(b, se.fit = TRUE)$se.fit)[rows],
       labels = sapply(b$smooth, function(s) s$label))
}
setting70c <- function(family, by, k, place, scale = 1.25) {
  draws <- lapply(1:20, function(i) draw70c(family, by, k, place, i, scale))
  list(family = family, by = by, k = rep_len(k, 4), place = place,
       scale = if (family == "quasipoisson" && scale > 0) "fixed" else "estimated", labels = draws[[1]]$labels,
       draws = lapply(draws, function(x) x[names(x) != "labels"]))
}
for (fam70c in c("quasipoisson", "quasibinomial")) {
  places70c <- c("default", "even", "uneven", "quantile", if (fam70c == "quasipoisson") "denser")
  g70c <- expand.grid(k = 5:20, place = places70c, by = c("Smoke_o", "Smoke"), stringsAsFactors = FALSE)
  s70c <- lapply(seq_len(nrow(g70c)), function(j) setting70c(fam70c, g70c$by[j], g70c$k[j], g70c$place[j]))
  if (fam70c == "quasipoisson") {
    for (k in list(c(9, 11, 9, 11), c(11, 9, 11, 9), c(9, 9, 11, 11), c(11, 11, 9, 9)))
      for (by in c("Smoke_o", "Smoke")) s70c[[length(s70c) + 1]] <- setting70c(fam70c, by, k, "default")
    for (k in 5:20) for (by in c("Smoke_o", "Smoke"))
      s70c[[length(s70c) + 1]] <- setting70c(fam70c, by, k, "default", scale = 0)
  }
  write_json(c(list(meta = meta), list(window = 5000, companies = 10, treaties = 100, scale_arg = 1.25,
                                       rows = seq(1, 5000, by = 250), settings = s70c)),
             file.path(out, paste0("select_factor_by_grid_", fam70c, ".json")), auto_unbox = TRUE, digits = I(10),
             matrix = "rowmajor")
}
# 71. A factor by on cr in bam(discrete = TRUE)'s compact design (docs/PLAN.md 0.3, slice 9, first step). bam.r's
# discrete block makes each factor-by smooth's by variable a dummy, as.numeric(by.var == by.level) on the by factor's
# nr rows of mf0, and puts it first (dt 2); the second marginal is G$X's columns for the smooth, the constrained basis
# (apply.by = FALSE, smoothCon keeps the constraint for a factor by). 71a: section 66's formula (the ordered by
# Smoke_o) on section 59's frame, the fit b66. 71b: an unordered by, deaths ~ Smoke + s(age, by = Smoke) +
# s(duration) + offset, on the same frame. Each records bam(..., fit = FALSE)'s compact design (section 52's
# xbd_inputs), Xbd at the fit's coefficients, XWXd and XWyd at the fit's weights, the fit's key results and
# predict.bamd on rows 10001 to 12000 (nd63).
compact71 <- function(f) {
  b <- bam(f, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE)
  G <- bam(f, family = quasipoisson, data = d59, method = "fREML", discrete = TRUE, fit = FALSE)
  stopifnot(isTRUE(b$converged), is.null(G$drop), all(G$qc == 0))
  w <- unname(b$weights)
  z <- unname(b$linear.predictors - b$offset + (b$y - b$fitted.values) / b$family$mu.eta(b$linear.predictors))
  stopifnot(isTRUE(all.equal(xbd_of(G, coef(b)) + d59$log_exposure_adj, unname(b$linear.predictors))))
  p <- predict(b, newdata = nd63, se.fit = TRUE)
  c(xbd_inputs(G), list(beta = unname(coef(b)), xb = xbd_of(G, coef(b)), w = w, xwx = xwxd_of(G, w),
    xwy = xwyd_of(G, w, z), bam = c(bench_summary(b, 1e4), list(scale = b$scale)),
    predict = list(first_row = 10000, n = 2000, eta = as.numeric(p$fit), se = as.numeric(p$se.fit))))
}
f71b <- deaths ~ Smoke + s(age, by = Smoke, bs = "cr") + s(duration, bs = "cr") + offset(log_exposure_adj)
put("factor_by_discrete", list(n = 1e4, companies = 10, treaties = 100,
  ordered = compact71(f66), unordered = compact71(f71b)))
# 72. summary.gam's smooth-term tests beside random effects (docs/PLAN.md 0.3, slice 9, third step): reTest (mgcv.r)
# passes every other smooth with $random set (bs = "re") to recov's re branch, which reads b$R. bam sets
# b$R <- chol(X'WX, pivot = TRUE) with its columns unpivoted (bgam.fitd, bam.r); where X'WX has rank r < p, LAPACK's
# dpstrf stops at r and its trailing p - r rows are left unfactored, and mgcv keeps them. 72a: one re term (X'WX has
# rank p - 1: the company indicator sums to the intercept), so that trailing block is one small diagonal entry; section
# 59's frame, the by smooths of the production formula, quasipoisson, scale fixed at disp_grain, select = TRUE. 72b:
# the production formula on section 59's frame (10 companies, 100 treaties, so company_treaty is nested in company and
# X'WX has rank p - 11). Records its tables and, for three draws, reTest with b$R rebuilt from X'WX times
# (1 + 1e-15 E), E symmetric standard normal: how far mgcv's own rows move under rounding-size changes to X'WX.
f72a <- deaths ~ Smoke + s(age, bs = "cr") + s(age, by = Smoke_o, bs = "cr", m = 1) + s(duration, bs = "cr") +
  s(duration, by = Smoke_o, bs = "cr", m = 1) + ti(AA, log_Face_Ct, bs = "cr") + s(company, bs = "re") +
  offset(log_exposure_adj)
summary72 <- function(b) {
  s <- summary(b)
  list(labels = sapply(b$smooth, function(m) m$label), random = unname(sapply(b$smooth, function(m) isTRUE(m$random))),
       xwx_rank = attr(b$R, "rank"), n_coef = length(coef(b)), edf = bench_edf(b), s_names = rownames(s$s.table),
       s_table = unname(s$s.table), p_table = list(names = rownames(s$p.table), estimate = unname(s$p.table[, 1]),
                                                    se = unname(s$p.table[, 2])))
}
b72a <- prod_fit(d59, f72a)
b72b <- prod_fit(d59)
stopifnot(isTRUE(b72a$converged), isTRUE(b72b$converged), attr(b72a$R, "rank") == length(coef(b72a)) - 1)
G72b <- bam(prod_formula, family = quasipoisson, weights = exposure_adj, data = d59, method = "fREML", discrete = TRUE,
            select = TRUE, scale = disp_grain, nthreads = 1, fit = FALSE)
xwx72b <- xwxd_of(G72b, unname(b72b$weights))
# How far b$R's unfactored trailing rows take crossprod(b$R) from X'WX depends on R's chol: R 4.3.3 keeps the rows
# dpstrf leaves (about 1900 here), the pinned R 4.6.1 returns them as zero (below 1). Recorded, not asserted; 72c's
# chol_zeroes_trailing says which this R does.
r_minus_xwx72b <- max(abs(crossprod(b72b$R) - xwx72b))
set.seed(72)
perturbed72 <- lapply(1:3, function(r) {
  E <- matrix(rnorm(length(xwx72b)), nrow(xwx72b)); E <- (E + t(E)) / 2
  R <- suppressWarnings(chol(xwx72b * (1 + 1e-15 * E), pivot = TRUE)); R[, attr(R, "pivot")] <- R
  b <- b72b; b$R <- R
  t(sapply(seq_along(b$smooth), function(i) unlist(mgcv:::reTest(b, i))))[, c("stat", "pval", "rank")]
})
# 72c: bam's b$R on its own: chol(A, pivot = TRUE) with its columns unpivoted, for a 6 x 6 A of rank 6 and of rank 3
# (A = crossprod(M), M integer valued), so the trailing block mgcv keeps is held exactly.
bam_r72 <- function(A) { R <- suppressWarnings(chol(A, pivot = TRUE)); R[, attr(R, "pivot")] <- R; list(a = A, r = R,
  rank = attr(R, "rank")) }
M72 <- matrix(c(3, 1, 4, 1, 5, 9, 2, 6, 5, 3, 5, 8, 9, 7, 9, 3, 2, 3, 8, 4, 6, 2, 6, 4, 3, 3, 8, 3, 2, 7, 9, 5, 0,
                2, 8, 8), 6)
r72c <- bam_r72(crossprod(M72[1:3, ]))
put("re_test_recov", list(bam_r = list(full = bam_r72(crossprod(M72)), deficient = r72c),
  chol_zeroes_trailing = all(r72c$r[4:6, ] == 0),
  n = 1e4, companies = 10, treaties = 100, scale_arg = disp_grain,
  one_re = summary72(b72a), production = c(summary72(b72b),
    list(r_minus_xwx = r_minus_xwx72b, perturbed = lapply(perturbed72, function(m) list(stat = unname(m[, 1]), pval = unname(m[, 2]),
                                                         rank = unname(m[, 3])))))))
# 73. The null deviance on each path (docs/PLAN.md 0.4.0, second item; finding 0006). bam takes the null deviance at the
# prior-weighted mean of y and ignores the offset (bam.r: null.deviance <- sum(family$dev.resids(object$y,
# weighted.mean(object$y, object$prior.weights), object$prior.weights))); gam.fit3 takes it at the weighted mean too
# (gam.fit3.r), and gam then refits the intercept with the offset when there is one (mgcv.r: glm(object$y ~
# offset(G$offset), family, weights)$deviance). summary.gam's dev.expl is (null.deviance - deviance) / null.deviance on
# both, and its r.sq ignores the offset on both. Section 59's frame, quasipoisson, weights = exposure_adj: 73a bam
# discrete with a formula offset (section 69a's fit), 73b the same with an offset= argument (69b), 73c bam without an
# offset, 73d a REML gam with a formula offset, 73e the REML gam without one. Each records deviance, null.deviance,
# dev.expl, r.sq, and the offset-aware null (glm with the offset, as gam computes it) for comparison.
null73 <- function(b, off) {
  s <- summary(b)
  aware <- glm(b$y ~ offset(off), family = b$family, weights = b$prior.weights)$deviance
  list(deviance = b$deviance, null_deviance = b$null.deviance, dev_expl = s$dev.expl, r_sq = s$r.sq,
       residual_df = s$residual.df, null_deviance_with_offset = aware, n_coef = length(coef(b)),
       edf_total = sum(b$edf))
}
f73 <- deaths ~ Smoke + s(age, bs = "cr") + offset(log_exposure_adj)
b73c <- bam(f69b, family = quasipoisson, data = d59, weights = exposure_adj, method = "fREML", discrete = TRUE,
            scale = 1.25)
g73d <- gam(f73, family = quasipoisson, data = d59, weights = exposure_adj, method = "REML")
g73e <- gam(deaths ~ Smoke + s(age, bs = "cr"), family = quasipoisson, data = d59, weights = exposure_adj,
            method = "REML")
stopifnot(isTRUE(b73c$converged), isTRUE(g73d$converged), isTRUE(g73e$converged))
zero73 <- rep(0, nrow(d59))
put("null_deviance_paths", list(n = 1e4, companies = 10, treaties = 100, scale_arg = 1.25,
  bam_formula_offset = null73(b69a, d59$log_exposure_adj), bam_argument_offset = null73(b69b, d59$log_exposure_adj),
  bam_no_offset = null73(b73c, zero73), gam_formula_offset = null73(g73d, d59$log_exposure_adj),
  gam_no_offset = null73(g73e, zero73)))
# 74. A constant offset and constant prior weights in a discrete bam (Polaris-re's use; 0.4.0). discrete.mf pads every
# column of mf0 to maxr rows with sample(mf0[[i]], maxr - me, replace = TRUE); a column with one value v >= 1 then
# draws from 1:v (sample's length-one rule), and one with v < 1 repeats v. The offset and (weights) are compressed and
# padded after every smooth and parametric variable, and the fit never reads their padded rows, so the fit does not
# depend on what fills them. Section 59's frame, quasipoisson, discrete fREML, scale = 1.25: 74a a formula offset of
# log(2) (below 1), 74b one of log(5) (above 1), 74c log(5) with weights 3 on every row, 74d log(5) as offset=. 74f
# records sample()'s draws themselves, which
# the fits cannot show: after set.seed(8547), sample(v, 12, replace = TRUE) and the next runif(1), for one value v
# below, at and above 1 (R's rejection sampling uses ceiling(log2(floor(v))) bits, so the stream moves on by v).
d74 <- d59
d74$off_small <- log(2); d74$off_big <- log(5); d74$w_const <- 3
f74 <- function(off) as.formula(paste0("deaths ~ Smoke + s(age, bs = \"cr\") + offset(", off, ")"))
b74a <- bam(f74("off_small"), family = quasipoisson, data = d74, weights = exposure_adj, method = "fREML",
            discrete = TRUE, scale = 1.25)
b74b <- bam(f74("off_big"), family = quasipoisson, data = d74, weights = exposure_adj, method = "fREML",
            discrete = TRUE, scale = 1.25)
b74c <- bam(f74("off_big"), family = quasipoisson, data = d74, weights = w_const, method = "fREML",
            discrete = TRUE, scale = 1.25)
b74d <- bam(deaths ~ Smoke + s(age, bs = "cr"), family = quasipoisson, data = d74, weights = exposure_adj,
            offset = off_big, method = "fREML", discrete = TRUE, scale = 1.25)
stopifnot(isTRUE(b74a$converged), isTRUE(b74b$converged), isTRUE(b74c$converged), isTRUE(b74d$converged))
fit74 <- function(b) {
  pt <- summary(b)$p.table
  c(bench_summary(b, 1e4), list(scale = b$scale, null_deviance = b$null.deviance,
    p_table = list(names = rownames(pt), estimate = as.numeric(pt[, 1]), se = as.numeric(pt[, 2]))))
}
put("bam_discrete_constant_offset", list(n = 1e4, companies = 10, treaties = 100, scale_arg = 1.25,
  offset_small = fit74(b74a), offset_big = fit74(b74b), offset_big_constant_weights = fit74(b74c),
  argument_offset_big = fit74(b74d),
  sample_draws = lapply(c(0.4, 1, 1.609, 3, 5, 5.7), function(v) {
    set.seed(8547); draws <- sample(v, 12, replace = TRUE)
    list(v = v, draws = draws, next_runif = runif(1))
  })))
# 75. The derivatives of a REML gam fit in the log smoothing parameters, and Vc, which is built from them:
# gam.fit3.post.proc and Vb.corr (gam.fit3.r). Until 0.5.0 these were compared with mgcv only in Polaris-re, where the
# engine came from (scripts/gam_hessian_probe.R, gam_vc_probe.R and gam_deriv_probe.R).
# 75a: those probes' two parametric designs with two paraPen penalties (n = 300; seeds 20261004 and 20260822), so that
# the design and the penalties are data and only the derivatives are under test. The hessian probe's five families and
# the vc probe's three, and beside the first five Gamma(log) and quasibinomial. Each records mgcv's selected sp,
# m$outer.info$hess (log(phi) last when the scale is estimated), X m$db.drho, Vp, Vc and m$sig2.
# With an estimated scale newton's conv.tol is 1e-9: mgcv's Hessian is taken at the log(phi) its search stopped at and
# hgam's at the stationary one, and at the default 1e-6 that alone moves the quasibinomial entries by 1.6e-6.
pen75 <- function(p) { S2 <- matrix(0, p, p); S2[2, 2] <- 1; list(crossprod(diff(diag(p), differences = 2)), S2) }
case75 <- function(X, family, y, w) {
  S <- pen75(ncol(X))
  m <- gam(y ~ 0 + X, family = family, weights = w, paraPen = list(X = S), method = "REML",
           control = gam.control(scalePenalty = FALSE,
                                 newton = list(conv.tol = if (family$family %in% c("poisson", "binomial")) 1e-6 else 1e-9)))
  stopifnot(isTRUE(m$converged))
  list(family = family$family, link = family$link, y = as.numeric(y), weights = w, sp = unname(m$sp),
       hess = m$outer.info$hess, deta_drho = unname(X %*% m$db.drho), Vp = unname(vcov(m)),
       Vc = unname(vcov(m, unconditional = TRUE)), sig2 = m$sig2)
}
x75 <- function(n) { x <- sort(runif(n, -2, 2)); unname(cbind(1, x, x^2, x^3, sin(x), cos(x), sin(2 * x), cos(2 * x))) }
one75 <- rep(1, 300)
set.seed(20261004); X75 <- x75(300); eta75 <- 0.8 * sin(1.5 * X75[, 2]) - 0.3 * X75[, 2]
hess75 <- list(
  poisson_log = case75(X75, poisson(), rpois(300, exp(eta75)), one75),
  binomial_logit = case75(X75, binomial(), rbinom(300, 30, plogis(eta75)) / 30, 30 * one75),
  binomial_cloglog = case75(X75, binomial(link = "cloglog"), rbinom(300, 20, 1 - exp(-exp(eta75))) / 20, 20 * one75),
  quasipoisson_log = case75(X75, quasipoisson(), rpois(300, exp(eta75)), one75),
  gaussian_identity = case75(X75, gaussian(), eta75 + rnorm(300, sd = 0.4), one75),
  Gamma_log = case75(X75, Gamma(link = "log"), rgamma(300, 5, rate = 5 / exp(eta75)), one75),
  quasibinomial_logit = case75(X75, quasibinomial(), rbinom(300, 30, plogis(eta75)) / 30, 30 * one75))
set.seed(20260822); X75v <- x75(300); eta75v <- 0.8 * sin(1.5 * X75v[, 2]) - 0.3 * X75v[, 2]
vc75 <- list(
  poisson_log = case75(X75v, poisson(), rpois(300, exp(eta75v)), one75),
  binomial_logit = case75(X75v, binomial(), rbinom(300, 30, plogis(eta75v)) / 30, 30 * one75),
  binomial_cloglog = case75(X75v, binomial(link = "cloglog"), rbinom(300, 20, 1 - exp(-exp(eta75v))) / 20, 20 * one75))
put("gam_rho_derivatives", list(penalties = pen75(8), hessian_probe = list(X = X75, cases = hess75),
                                vc_probe = list(X = X75v, cases = vc75)))
# 75b: gam_deriv_probe.R's design (n = 200, seed 20260822): d(eta)/d(rho) and d(w)/d(rho) as central differences of
# mgcv's own linear predictor and working weights (m$weights) between refits at rho +/- h, sp supplied so that nothing
# is searched, and epsilon tightened so that PIRLS's own stopping error is not divided by h. h = 1e-2 and 5e-3 show the
# h^2 truncation error; at 1e-4 the difference is down to rounding.
set.seed(20260822); n <- 200; x1 <- sort(runif(n, -2, 2))
X75b <- unname(cbind(1, x1, x1^2, sin(x1), cos(x1), x1^3)); rho75 <- c(1, 0.5); h75 <- c(1e-2, 5e-3, 1e-4)
fd75 <- function(family, y, w) {
  at <- function(rho) {
    m <- gam(y ~ 0 + X75b, family = family, weights = w, method = "REML",
             paraPen = list(X75b = c(pen75(6), list(sp = exp(rho)))),
             control = gam.control(scalePenalty = FALSE, epsilon = 1e-13))
    list(eta = as.numeric(m$linear.predictors), w = as.numeric(m$weights))
  }
  diffs <- lapply(h75, function(h) {
    d <- lapply(1:2, function(j) { e <- replace(c(0, 0), j, h); up <- at(rho75 + e); dn <- at(rho75 - e)
      list(eta = (up$eta - dn$eta) / (2 * h), w = (up$w - dn$w) / (2 * h)) })
    list(h = h, deta_drho = sapply(d, `[[`, "eta"), dw_drho = sapply(d, `[[`, "w"))
  })
  c(list(family = family$family, link = family$link, y = as.numeric(y), weights = w, eta = at(rho75)$eta),
    list(differences = diffs))
}
eta75b <- 0.4 * x1 - 0.2 * x1^2; w75b <- rep(25, n)
put("gam_rho_differences", list(X = X75b, penalties = pen75(6), rho = rho75, cases = list(
  poisson_log = fd75(poisson(), rpois(n, exp(eta75b)), rep(1, n)),
  binomial_logit = fd75(binomial(), rbinom(n, 25, plogis(eta75b)) / 25, w75b),
  binomial_cloglog = fd75(binomial(link = "cloglog"), rbinom(n, 25, 1 - exp(-exp(eta75b))) / 25, w75b))))
# 75c: record75 for every REML gam fixture above, by fixture name. With an estimated scale and select = TRUE one
# smoothing parameter sits on a flat REML ridge (sections 36b, 37b, 40b), and mgcv's own unconditional se moves with
# the place newton stops there; those three are also refitted at conv.tol = 1e-9, and the refit's sp and
# unconditional se recorded, with the largest relative change from the default fit. (newton passes conv.tol / 100 on as
# PIRLS's epsilon. At 1e-12 that is 1e-14, which the Gamma deviance's rounding never meets: every trial step then runs
# to maxit, and a fit takes 13 s against 0.2 s here, and could take far longer where the search stops later.)
tight75 <- function(name, f, family, d) {
  m <- gam(as.formula(f), family = family, data = d, method = "REML", select = TRUE,
           control = gam.control(newton = list(conv.tol = 1e-9)))
  se <- as.numeric(predict(m, se.fit = TRUE, unconditional = TRUE)$se.fit)[all75[[name]]$rows]
  all75[[name]]$tight <<- list(sp = unname(m$sp), se_unconditional = se,
                               change = max(abs(se / all75[[name]]$se_unconditional - 1)))
}
tight75("gam_gaussian_cr_select_reml", f36, gaussian(), d28)
tight75("gam_gamma_log_cr_select_reml", f37, Gamma(link = "log"), d28)
tight75("gam_gamma_inverse_cr_select_reml", f37, Gamma(), d28)
put("gam_unconditional_se", list(fits = all75))
# 75d: gam.reparam (gam.fit3.r) over get_stableS (gdi.c): log|S|+ and its first two derivatives in the log smoothing
# parameters, on overlapping penalties whose smoothing parameters are far apart: section 9b's (cr beside sz) and
# section 26d's (te), both with select = TRUE. The first row of log_sp for each is that fit's own. S is each penalty
# in the full coefficient layout; UrS is estimate.gam's (mini.roots in the penalties' joint range space).
reparam75 <- function(G, lsp) {
  p <- ncol(G$X)
  Y <- mgcv:::totalPenaltySpace(G$S, G$H, G$off, p)$Y
  UrS <- lapply(mgcv:::mini.roots(G$S, G$off, p, G$rank), function(r) t(Y) %*% r)
  list(S = lapply(seq_along(G$S), function(i) pad(G$S[[i]], G$off[i], p)), rank = ncol(Y), log_sp = lsp,
       values = lapply(seq_len(nrow(lsp)), function(i) {
         rp <- mgcv:::gam.reparam(UrS, lsp[i, ], 2)
         list(det = as.numeric(rp$det), det1 = as.numeric(rp$det1), det2 = rp$det2)
       }))
}
G75sz <- gam(as.formula(f10), family = binomial(link = "cloglog"), weights = n, data = d10,
             knots = list(x = sz_knots), method = "REML", select = TRUE, fit = FALSE)
G75te <- gam(as.formula(f26b1), family = binomial(link = "cloglog"), weights = n, data = d26b, knots = te_knots,
             method = "REML", select = TRUE, fit = FALSE)
put("gam_reparam_logdet", list(cases = list(
  sz_select = reparam75(G75sz, unname(rbind(log(m10s$sp), c(0, 0, 0, 0, 0, 0), c(18, 0, 0, 6, 9, 2), c(0, 18, 12, 4, -4, 8)))),
  te_select = reparam75(G75te, unname(rbind(log(m26d2$sp), c(0, 0, 0), c(16, 2, 8), c(-6, 10, 3)))))))
# 76. Vc of a discrete bam: bgam.fitd's "sp uncertainty correction" (bam.r), Vp + J Vrho J' with J = prop$db and Vrho
# from eigen(prop$hess), eigenvalues at or below zero dropped, both from the last Sl.fitChol. There is no second-order
# term. Section 20 holds vcov(b14, unconditional = TRUE) for the exit fit.
# 76a: record76 for every discrete bam fixture written through bam_disc_case, by fixture name; and first one more, section
# 8a's f + s(x) + s(f, x, bs = "sz") as a discrete bam without select, whose rank is 18 of 20.
b76 <- bam(as.formula(f8a), family = binomial(link = "cloglog"), weights = n, data = d10, knots = list(x = sz_knots),
           method = "fREML", discrete = TRUE)
stopifnot(b76$rank == length(coef(b76)) - 2)
put("bam_discrete_binomial_cloglog_f_sz", bam_disc_case(b76, d10, f8a, "binomial(link='cloglog')",
                                                         c(list(knots = list(x = sz_knots)), bam_rank(b76))))
put("bam_discrete_unconditional_se", list(fits = all76))
# 76b: the same on the production frame's fits, 10^4 rows (sections 59, 61, 66, 68 and 69): random effects, a numeric by
# on one, an ordered by, a fixed scale, and an offset beside prior weights. Rows and data as prod_frame(1e4, 10, 100).
put("bam_discrete_unconditional_se_production", list(n = 1e4, companies = 10, treaties = 100, fits = list(
  two_re = record76(b59, d59), re_numeric_by = record76(b61, d61), ordered_by = record76(b66, d59),
  fixed_scale = record76(b68, d59), offset_weights = record76(b69a, d59))))
# 76c: the correction on its own. A gaussian fit's X'WX is the same at every iteration, so the coefficients, crossprod(R)
# and sp that bam returns are those the last Sl.fitChol saw, and hgam's Hessian, db and Vc can be formed at them.
vc76 <- lapply(c(cr = FALSE, cr_select = TRUE), function(sel) {
  b <- bam(as.formula(f36), family = gaussian, data = d28, method = "fREML", discrete = TRUE, select = sel)
  list(select = sel, sp = unname(b$sp), sig2 = b$sig2, coef = unname(coef(b)), xwx = unname(crossprod(b$R)),
       hess = unname(as.matrix(b$outer.info$hess)), db_drho = unname(b$db.drho), Vp = unname(b$Vp), Vc = unname(b$Vc))
})
put("bam_discrete_vc", list(formula = f36, fits = vc76))
# 77. A REML gam whose design holds a direction the data cannot identify.
# 77a: where newton starts. estimate.gam (mgcv.r) takes initial.spg's smoothing parameters from the whole of G$X;
# gdi1 drops the redundant coefficient later, inside each fit. initial.sp scales all of them by 10 until the mean of
# ldxx / (ldxx + ldss) over the penalised coefficients is just above 0.4, so leaving one column out can move every
# start by a decade, and with it the place the search stops. y ~ f + s(x) + s(z) + ti(x, z) + s(x, by = f) has one
# such direction (s(x) and its by copies share a linear part), and at these k the mean sits at 0.40 to 0.41. Two
# draws where it matters: hgam 0.5.0, which left the column out, stopped 0.49 and 9.3e-3 from mgcv on eta.
f77 <- "y ~ f + s(x, bs='cr', k=8) + s(z, bs='cr', k=5) + ti(x, z, bs='cr', k=c(8, 5)) + s(x, bs='cr', k=8, by=f) + offset(lE)"
start77 <- function(G) as.numeric(mgcv:::initial.spg(G$X, G$y, G$w, G$family, G$S, G$rank, G$off, offset = G$offset,
                                                      L = G$L, lsp0 = G$lsp0, E = G$Eb))
r77a <- lapply(c(21, 13), function(seed) {
  set.seed(seed); n <- 800
  d <- data.frame(x = round(runif(n, 20, 95)), z = round(runif(n, 1, 26)), f = factor(sample(c("NS", "S"), n, TRUE)))
  d$lE <- rnorm(n, 4, 1.2) - ((d$x - 52) / 30)^2
  d$y <- rpois(n, exp(d$lE - 7.6 + 0.085 * (d$x - 40) - 0.7 * exp(-d$z / 5) +
                      (d$f == "S") * (0.6 - 0.008 * (d$x - 45)) + 0.01 * (d$x - 50) * exp(-d$z / 4)))
  m <- gam(as.formula(f77), family = poisson, data = d, method = "REML")
  G <- gam(as.formula(f77), family = poisson, data = d, method = "REML", fit = FALSE)
  c(gam_case(m, d, f77, "poisson"), list(rank = m$rank, start = start77(G)))
})
put("gam_poisson_redundant_start_reml", list(cases = r77a))
# 77b: ti(x, z) beside s(x) and s(z) on a grid with gaps: attained age by duration, issue ages 20 to 70 only.
# gam.side (mgcv.r) looks for columns of the ti term that depend on the main effects. Its with.pen argument decides
# whether the penalties count: TRUE since 1.9-2, where only a direction no penalty touches is a dependence, FALSE up
# to 1.9-1, where columns that depend on the data alone are deleted, which changes the model. hgam follows the pinned
# version. A local R with 1.9-1 is given the newer default here, so that tier 1 holds the same model; in the pinned
# image nothing is changed. deleted_without_penalties records what the older default would delete.
# 77c: designs where the newer rule deletes a column too: z varies only at x = 5, and x only at z = 8, so the product
# of the two linear parts is zero in every row. The column is gone before initial.spg sees G$X, so it moves the start.
# Three cases: a first draw; one where a start that counts the column stops 2.5e-3 from mgcv on eta (PR #141 review);
# and one beside a factor by of the same covariate, whose redundant direction gam.side leaves in G$X.
side77 <- function(value) {
  g <- get("gam.side", asNamespace("mgcv")); formals(g)$with.pen <- value; assignInNamespace("gam.side", g, "mgcv")
}
own77 <- eval(formals(get("gam.side", asNamespace("mgcv")))$with.pen)
stopifnot(own77 == (packageVersion("mgcv") >= "1.9.2"))
deleted77 <- function(G) as.integer(unlist(lapply(G$smooth, function(s) attr(s, "del.index"))))
gap77 <- function(f, d) {
  if (own77) side77(FALSE)
  old <- deleted77(gam(as.formula(f), family = poisson, data = d, method = "REML", fit = FALSE))
  side77(TRUE)
  m <- gam(as.formula(f), family = poisson, data = d, method = "REML")
  G <- gam(as.formula(f), family = poisson, data = d, method = "REML", fit = FALSE)
  r <- c(gam_case(m, d, f, "poisson"),
         list(rank = m$rank, start = start77(G), deleted = I(deleted77(m)), deleted_without_penalties = I(old)))
  side77(own77)
  r
}
set.seed(77); g77 <- expand.grid(age = 20:96, dur = 1:26)
g77 <- g77[g77$age - g77$dur + 1 >= 20 & g77$age - g77$dur + 1 <= 70, ]
g77$lE <- rnorm(nrow(g77), 5.4, 1.2) - ((g77$age - 52) / 30)^2
g77$y <- rpois(nrow(g77), exp(g77$lE - 7.6 + 0.085 * (g77$age - 40) - 0.7 * exp(-g77$dur / 5) +
                              0.01 * (g77$age - 50) * exp(-g77$dur / 4)))
f77b <- "y ~ s(age, bs='cr', k=13) + s(dur, bs='cr', k=6) + ti(age, dur, bs='cr', k=c(13, 6)) + offset(lE)"
r77b <- gap77(f77b, g77)
stopifnot(length(r77b$deleted) == 0, length(r77b$deleted_without_penalties) > 0)
put("gam_poisson_ti_gaps_reml", r77b)
cross77 <- function(n) rbind(data.frame(x = rep(5, n), z = runif(n, 1, 20)), data.frame(x = runif(n, 0, 10), z = rep(8, n)))
set.seed(1); d77c1 <- cross77(300); d77c1$y <- rpois(600, exp(1 + sin(d77c1$x / 2) + cos(d77c1$z / 4)))
set.seed(12); n <- sample(c(60, 150, 300), 1); k77 <- c(sample(5:8, 1), sample(4:6, 1)); s77 <- runif(1, .2, 1.5); stopifnot(k77 == 6); b77 <- runif(1, -1, 3)
d77c2 <- cross77(n); d77c2$y <- rpois(2 * n, exp(b77 + s77 * sin(d77c2$x / 2) + s77 * cos(d77c2$z / 4)))
set.seed(3); d77c3 <- cross77(250); d77c3$g <- factor(sample(c("a", "b"), 500, TRUE))
d77c3$y <- rpois(500, exp(1 + 0.7 * sin(d77c3$x / 2) + 0.6 * cos(d77c3$z / 4) + 0.3 * (d77c3$g == "b")))
f77c <- "s(x, bs='cr', k=6) + s(z, bs='cr', k=6) + ti(x, z, bs='cr', k=c(%d, %d))"
r77c <- list(gap77(paste("y ~", sprintf(f77c, 5, 5)), d77c1), gap77(paste("y ~", sprintf(f77c, 6, 6)), d77c2),
             gap77(paste("y ~ g +", sprintf(f77c, 5, 5), "+ s(x, bs='cr', k=6, by=g)"), d77c3))
stopifnot(sapply(r77c, function(r) length(r$deleted)) == 1)
put("gam_poisson_ti_cross_reml", list(cases = r77c))

# 78. REML gams that hgam up to 0.6.0 stopped on with an error.
# 78a: a log link with a mean far from 1 and no offset, and a gaussian fit with little noise. P-IRLS from coef = 0
# overflows on the first four, where gam.fit3 starts from mustart and halves a diverging step; the fifth has smoothing
# parameters below 1e-2. eta_fixed: the same model at m$sp, the P-IRLS alone.
f78 <- "y ~ s(x, bs='cr', k=8) + s(z, bs='cr', k=6)"
r78a <- lapply(list(list("poisson", 4, 781), list("poisson", 8, 782), list("quasipoisson", 5, 783), list("Gamma(link='log')", 6, 784),
                    list("gaussian", 2, 785)), function(a) {
  set.seed(a[[3]]); n <- 250; d <- data.frame(x = runif(n), z = runif(n)); e <- a[[2]] + 0.7 * sin(6 * d$x) + d$z^2
  d$y <- switch(substr(a[[1]], 1, 5), poiss = rpois(n, exp(e)), quasi = rnbinom(n, mu = exp(e), size = 20),
                Gamma = rgamma(n, 3, rate = 3 / exp(e)), gauss = e + rnorm(n) * 1e-4)
  fam <- eval(parse(text = a[[1]])); m <- gam(as.formula(f78), family = fam, data = d, method = "REML")
  mf <- gam(as.formula(f78), family = fam, data = d, method = "REML", sp = m$sp, control = gam.control(epsilon = 1e-12))
  c(gam_case(m, d, f78, a[[1]]), list(eta_fixed = as.numeric(predict(mf))))
})
put("gam_mean_far_from_one_reml", list(cases = r78a))
# 78b: 77c's two lines of the plane, over more draws of its size, basis dimensions and signal: on the first two P-IRLS
# from coef = 0 overflows (at the start, and at a later trial), on the third one ti smoothing parameter is 7e-6, and the
# fourth has both.
side77(TRUE)
r78b <- lapply(c(20, 14, 17, 97), function(seed) {
  set.seed(seed); n <- sample(c(60, 150, 300), 1); k <- c(sample(5:8, 1), sample(4:6, 1)); s <- runif(1, .2, 1.5); b <- runif(1, -1, 3)
  d <- cross77(n); d$y <- rpois(2 * n, exp(b + s * sin(d$x / 2) + s * cos(d$z / 4)))
  f <- paste("y ~", sprintf(f77c, k[1], k[2])); m <- gam(as.formula(f), family = poisson, data = d, method = "REML")
  stopifnot(m$outer.info$conv == "full convergence")
  c(gam_case(m, d, f, "poisson"), list(seed = seed))
})
side77(own77)
stopifnot(min(r78b[[3]]$sp) < 1e-4, min(r78b[[4]]$sp) < 1e-2)
put("gam_poisson_two_lines_reml", list(cases = r78b))
# 79. Very small grids: 12 rows and a te() of 20 coefficients. mgcv reports full convergence, without a warning, on fits
# that pass through every value, whose scale and standard errors are then far too small. hgam warns below 1.25 residual
# degrees of freedom when the scale is estimated (finding 0007); these are draws on both sides of that line.
f79 <- "y ~ te(x, z, bs='cr', k=c(5, 4))"
r79 <- lapply(list(list("gaussian", 7929), list("gaussian", 7953), list("gaussian", 7986), list("Gamma(link='log')", 7970),
                   list("Gamma(link='log')", 7969), list("quasipoisson", 7904), list("quasipoisson", 7973), list("poisson", 7985)), function(a) {
  set.seed(a[[2]]); n <- 12; d <- data.frame(x = sample(1:12), z = sample(rep(1:4, 3))); e <- 1.5 + sin(d$x / 3) + 0.3 * d$z
  d$y <- switch(substr(a[[1]], 1, 5), gauss = e + rnorm(n) * 0.3, Gamma = rgamma(n, 10, rate = 10 / exp(e)),
                quasi = rpois(n, exp(e) / 2) * 2, poiss = rpois(n, exp(e)))
  warned <- FALSE
  m <- withCallingHandlers(gam(as.formula(f79), family = eval(parse(text = a[[1]])), data = d, method = "REML"),
                           warning = function(w) { warned <<- TRUE; invokeRestart("muffleWarning") })
  stopifnot(m$outer.info$conv == "full convergence", !warned)
  c(gam_case(m, d, f79, a[[1]]), list(seed = a[[2]], truth = e))
})
put("gam_very_small_grid_reml", list(cases = r79))
# 80. Five very small grids (finding 0007's P1, P96, P98, P147 and P159: 16 to 52 cells of made-up deaths by age and
# year, docs/findings/very_small_grids/designs.py) where the REML score keeps falling towards a fit through every value
# and also has a proper minimum. From its own start mgcv reaches that minimum on P1 only, and on the other four runs for
# up to 92 s into a step failure. Started at sp = 100 throughout it converges there, without a warning, on all five.
g80 <- read.csv("oracle/small_grids_80.csv")
r80 <- lapply(c("P1", "P96", "P98", "P147", "P159"), function(id) {
  d <- g80[g80$design == id, ]; ages <- length(unique(d$age)); years <- length(unique(d$year))
  d <- data.frame(age = d$age, year = d$year, yf = as.character(d$year), y = d$deaths, lo = d$log_expected,
                  slope = (d$age - sum(d$age * d$deaths) / sum(d$deaths)) / 10)
  f <- sprintf(paste("y ~ s(age, bs='cr', k=%d) + s(year, bs='cr', k=%d) + ti(age, year, bs='cr', k=c(%d, %d))",
                     "+ s(yf, bs='re') + s(yf, bs='re', by=slope) + offset(lo)"), min(20, ages), min(7, years), min(12, ages), min(7, years))
  warned <- FALSE
  m <- withCallingHandlers(gam(as.formula(f), family = quasipoisson, data = transform(d, yf = factor(yf)), method = "REML",
                               in.out = list(sp = rep(100, 6), scale = 1)),
                           warning = function(w) { warned <<- TRUE; invokeRestart("muffleWarning") })
  stopifnot(m$outer.info$conv == "full convergence", !warned)
  c(gam_case(m, d, f, "quasipoisson"), list(design = id))
})
put("gam_small_grid_second_search_reml", list(cases = r80))
# 81. A discrete bam with a factor level whose rows all have prior weight 0, so the data leave a coefficient free that no
# penalty holds. Sl.fitChol (fast-REML.r) drops one, and the edf per term is from its PP. With weight 0 on level c, X'WX has
# a zero row; with weight 0 on the reference level a, the intercept is the sum of the other levels' columns, so X'WX + S is
# singular to rounding only; with level p of a second factor as well, twice. 300 made-up rows.
set.seed(81); n81 <- 300
d81 <- data.frame(x = round(runif(n81), 2), g = sample(c("a", "b", "c"), n81, TRUE), h = sample(c("p", "q", "r"), n81, TRUE),
                  w = sample(1:3, n81, TRUE))
e81 <- 0.5 + sin(5 * d81$x) + 0.4 * (d81$g == "b")
y81 <- list(gaussian = round(rnorm(n81, e81, 0.3), 3), poisson = rpois(n81, exp(e81)))
z81 <- list(c = d81$g == "c", a = d81$g == "a", ap = d81$g == "a" | d81$h == "p")
r81 <- do.call(c, lapply(names(z81), function(z) lapply(c("gaussian", "poisson", "quasipoisson"), function(fam) {
  d <- d81; d$w[z81[[z]]] <- 0; d$y <- y81[[if (fam == "gaussian") "gaussian" else "poisson"]]
  f <- paste0("y ~ g + ", if (z == "ap") "h + ", "s(x, bs='cr', k=8)")
  m <- bam(as.formula(f), family = fam, data = transform(d, g = factor(g), h = factor(h)), weights = w, method = "fREML",
           discrete = TRUE)
  p <- predict(m, se.fit = TRUE); s <- m$smooth[[1]]
  stopifnot(isTRUE(m$converged), m$rank == length(coef(m)) - (if (z == "ap") 2 else 1))
  list(data = d, formula = f, family = fam, zero = z, sp = unname(m$sp), edf_smooth = sum(m$edf[s$first.para:s$last.para]),
       edf_total = sum(m$edf), scale = m$sig2, eta = as.numeric(p$fit), se = as.numeric(p$se.fit))
})))
put("bam_discrete_zero_weight_level", list(cases = r81))
# 82. A discrete bam on few rows whose true effects are straight lines, so smoothing parameters reach 1e9 and more.
# bgam.fitd fits after Sl.initial.repara (fast-REML.r), which gives the line, what the penalty leaves free, coordinates
# of its own. Without it X'WX is lost to rounding beside lambda S there and Sl.fitChol's rank test drops the line.
fit82 <- function(seed, n, fam) {
  set.seed(seed)
  d <- data.frame(x = round(runif(n), 3), z = round(runif(n), 3)); e <- -0.5 + d$x + 0.5 * d$z
  d$y <- if (fam == "gaussian") round(rnorm(n, e, 0.5), 3) else rpois(n, exp(e))
  f <- "y ~ s(x, bs='cr', k=15) + s(z, bs='cr', k=15) + ti(x, z, bs='cr', k=c(6, 6))"
  m <- bam(as.formula(f), family = fam, data = d, method = "fREML", discrete = TRUE)
  stopifnot(isTRUE(m$mgcv.conv), m$rank == length(coef(m)))
  p <- predict(m, se.fit = TRUE)
  list(data = d, formula = f, family = fam, sp = unname(m$sp), edf_total = sum(m$edf),
       edf = sapply(m$smooth, function(s) sum(m$edf[s$first.para:s$last.para])), eta = as.numeric(p$fit),
       se = as.numeric(p$se.fit))
}
s82 <- list(c(27, 100), c(57, 100), c(29, 50), c(16, 100)); f82 <- c("gaussian", "gaussian", "quasipoisson", "poisson")
put("bam_discrete_straight_lines", list(cases = Map(function(a, fam) fit82(a[1], a[2], fam), s82, f82)))
# 82b. Supplied cr knots that lie far apart: genuine eigenvalues of the penalty are then as small as 9e-11 of the largest and
# less, and Sl.setup takes the penalty's rank from the smooth (k - 2), not from them.
far82 <- function(seed, K, curve, by = FALSE, fam = "gaussian") {
  set.seed(seed); n <- 400
  d <- data.frame(x = K[(seq_len(n) - 1) %% 8 + 1], g = sample(c("a", "b"), n, TRUE))
  e <- if (curve) sin(log1p(d$x)) else d$x / max(K)
  d$y <- if (fam == "gaussian") round(rnorm(n, e, 0.5), 3) else rpois(n, exp(e))
  f <- if (by) "y ~ g + s(x, bs='cr', k=8, by=g)" else "y ~ s(x, bs='cr', k=8)"
  m <- bam(as.formula(f), family = fam, data = transform(d, g = factor(g)), knots = list(x = K), method = "fREML",
           discrete = TRUE)
  stopifnot(isTRUE(m$mgcv.conv), m$rank == length(coef(m)), m$smooth[[1]]$rank == 6)
  p <- predict(m, se.fit = TRUE)
  list(data = d, formula = f, family = fam, knots = K, sp = unname(m$sp), edf_total = sum(m$edf),
       edf = I(sapply(m$smooth, function(s) sum(m$edf[s$first.para:s$last.para]))), eta = as.numeric(p$fit),
       se = as.numeric(p$se.fit))
}
K82 <- list(c(0, 1, 2, 4, 10, 100, 1000, 5000), c(0, 1, 2, 5, 50, 1000, 20000, 50000))
d82 <- data.frame(x = seq(0, 1, length.out = 200), g = factor(rep(c("a", "b"), 100)), v = rep(1:4, 50)); d82$y <- sin(d82$x)
t82 <- c("s(x, bs='cr', k=7)", "s(x, bs='cs', k=7)", "s(x, bs='tp', k=7)", "s(x, bs='ts', k=7)", "s(x, bs='ps', k=7)",
         "s(x, bs='cc', k=7)", "s(x, bs='cr', k=7, by=v)", "s(x, bs='ts', k=7, by=v)", "s(x, bs='ps', k=7, by=v)",
         "s(x, bs='cc', k=7, by=v)", "s(x, bs='cs', k=7, by=g)", "s(x, bs='tp', k=7, by=g)")
put("bam_discrete_far_knots", list(
  cases = list(far82(1, K82[[1]], FALSE), far82(2, K82[[2]], FALSE), far82(3, K82[[2]], TRUE), far82(4, K82[[1]], FALSE, by = TRUE),
               far82(5, K82[[1]], FALSE, fam = "poisson")),
  ranks = lapply(t82, function(t) list(term = t, rank = I(sapply(
    gam(as.formula(paste("y ~", t)), data = d82, fit = FALSE)$smooth, function(s) s$rank))))))
cat("fixtures written to", out, "with mgcv", meta$mgcv, "tier", meta$tier, "\n")
