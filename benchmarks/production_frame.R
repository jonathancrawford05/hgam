# The production-shaped benchmark of docs/PLAN.md ("0.3: the production specification"), mgcv's side.
# Usage: Rscript benchmarks/production_frame.R N FILE [REPEATS] [COMPANIES] [TREATIES]
# Builds the frame benchmarks/production_frame.py builds (the same integer codes: exact integer arithmetic in doubles
# below 2^53, as large_frame.R), fits the production formula with bam(discrete = TRUE, select = TRUE,
# scale = disp_grain, nthreads = 1), and writes the JSON large_frame.R writes (bench_summary) with summary's smooth-term
# table (prod_summary_record). The formula is
# reconstructed from PLAN 0.3's gap table (Jonathan's exact text is not in the repository); k values are mgcv's
# defaults. oracle/make_fixtures.R (section 58) sources this file after large_frame.R for prod_frame_integers,
# prod_frame and prod_fit; the main block runs only under Rscript.
suppressPackageStartupMessages({library(mgcv); library(jsonlite)})
if (!exists("bench_summary")) {
  here <- dirname(sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1]))
  source(file.path(here, "large_frame.R"))
}

prod_streams <- list(age = c(31, 41, 48271), dur = c(37, 43, 16807), face = c(41, 47, 69621),
                     smoke = c(43, 53, 39373), pref = c(47, 59, 40692), treaty = c(53, 61, 40014),
                     expo = c(59, 67, 48271), u = c(61, 71, 16807), comp = c(67, 73, 69621),
                     comp_pw = c(71, 79, 39373), tr = c(73, 83, 40692))
prod_hash <- function(i, s) {
  p <- prod_streams[[s]]
  (((i * i + p[1] * i + p[2]) %% bench_P) * p[3]) %% bench_P
}
disp_grain <- 1.25  # the fixed dispersion production passes as scale

# The frame's integer codes at 0-based row indices i (doubles holding integers); production_frame.py's
# frame_integers, line for line. Every ratio below is positive, so bench_div is Python's //.
prod_frame_integers <- function(i, companies = 100, treaties = 1000) {
  age <- 20 + prod_hash(i, "age") %% 56
  dur <- 1 + prod_hash(i, "dur") %% 25
  face <- prod_hash(i, "face") %% 41
  smoke <- as.numeric(prod_hash(i, "smoke") %% 5 == 0)
  pref <- prod_hash(i, "pref") %% 3
  treaty <- prod_hash(i, "treaty") %% treaties
  company <- treaty %% companies
  expo <- 50 + prod_hash(i, "expo") %% 951
  wear <- pmax(0, 16 - dur)
  elite <- (1 - smoke) * (pref == 2); npref <- (1 - smoke) * (pref == 1); tbpref <- smoke * (pref >= 1)
  pref_wo <- as.numeric(pref >= 1)
  a40 <- 40 * (age + dur - 1)
  r <- bench_div(240000000 + a40^3, 80000)
  r <- bench_div(r * (7600 + smoke * (11400 - 2 * a40)), 7600)
  r <- bench_div(r * (150000 - wear * (3000 * elite + 2000 * npref + 1500 * tbpref)), 150000)
  r <- bench_div(r * (10000 - 150 * (face - 20)), 10000)
  r <- bench_div(r * (600 + 40 * pmin(dur, 10)), 1000)
  r <- bench_div(r * (800 + prod_hash(company, "comp") %% 401), 1000)
  r <- bench_div(r * (1000 + pref_wo * (prod_hash(company, "comp_pw") %% 301 - 150)), 1000)
  r <- bench_div(r * (900 + prod_hash(treaty, "tr") %% 201), 1000)
  deaths <- bench_div(expo * r + prod_hash(i, "u") %% 1e9, 1e9)
  list(age = age, dur = dur, face = face, smoke = smoke, elite = elite * wear, npref = npref * wear,
       tbpref = tbpref * wear, pref_wo = pref_wo, company = company, treaty = treaty, expo = expo, deaths = deaths)
}

prod_frame <- function(n, companies = 100, treaties = 1000) {
  z <- prod_frame_integers(as.numeric(0:(n - 1)), companies, treaties)
  smoke <- c("NS", "S")[z$smoke + 1]
  face <- (z$face - 20) / 10
  exposure <- z$expo / 100
  data.frame(age = z$age, duration = z$dur, AA = z$age + z$dur - 1, Dur = z$dur, log_Face_C = face,
             log_Face_Ct = pmin(pmax(face, -1), 1.5),
             Smoke = factor(smoke, levels = c("NS", "S")), Smoke_o = factor(smoke, levels = c("NS", "S"), ordered = TRUE),
             Pfd_NTelite_Eff = z$elite / 15, Pfd_NTpref_Eff = z$npref / 15, Pfd_TBpref_Eff = z$tbpref / 15,
             prefWO = z$pref_wo,
             company = factor(sprintf("C%04d", z$company), levels = sprintf("C%04d", 0:(companies - 1))),
             company_treaty = factor(sprintf("T%05d", z$treaty), levels = sprintf("T%05d", 0:(treaties - 1))),
             exposure_adj = exposure, log_exposure_adj = log(exposure), deaths = z$deaths)
}

prod_formula <- deaths ~ Smoke + Pfd_NTelite_Eff + Pfd_NTpref_Eff + Pfd_TBpref_Eff +
  s(age, bs = "cr") + s(age, by = Smoke_o, bs = "cr", m = 1) +
  s(duration, bs = "cr") + s(duration, by = Smoke_o, bs = "cr", m = 1) +
  s(log_Face_C, bs = "cr") + ti(AA, Dur, bs = "cr") + ti(AA, log_Face_Ct, bs = "cr") +
  s(company, bs = "re") + s(company, bs = "re", by = prefWO) + s(company_treaty, bs = "re") +
  offset(log_exposure_adj)
# knots: bam's knots argument (a list, one vector per covariate); NULL is mgcv's default placement.
prod_fit <- function(d, formula = prod_formula, knots = NULL) {
  bam(formula, family = quasipoisson, weights = exposure_adj, data = d, knots = knots, method = "fREML",
      discrete = TRUE, select = TRUE, scale = disp_grain, nthreads = 1)
}

# Whether this R's chol(pivot = TRUE) zeroes the rows LAPACK's dpstrf leaves unfactored, on make_fixtures.R section
# 72c's rank-3 case (R 4.6.1 does, R 4.3.3 does not). Where it does not, mgcv's b$R carries those rows, and the
# p-values and the re rows of summary(b)$s.table follow them (tests/test_production_fit.py), so benchmarks/compare.py
# holds only Ref.df and the non-re Chi.sq.
prod_chol_zeroes_trailing <- function() {
  all(suppressWarnings(chol(crossprod(matrix(c(3, 1, 4, 2, 6, 5, 9, 7, 9, 8, 4, 6, 3, 3, 8, 9, 5, 0), 3)),
                            pivot = TRUE))[4:6, ] == 0)
}

# summary.gam's smooth-term table of the fit b (slice 9, seventh step: the smooth-term rows of docs/PRIORITIES.md at
# full size), with which rows are random effects (reTest passes the others to recov's re branch).
prod_summary_record <- function(b) {
  st <- summary(b)$s.table
  list(s_names = rownames(st), s_columns = colnames(st), s_table = unname(st),
       random = unname(sapply(b$smooth, function(s) isTRUE(s$random))),
       chol_zeroes_trailing = prod_chol_zeroes_trailing())
}

prod_run <- function(n, repeats = 3, companies = 100, treaties = 1000) {
  d <- prod_frame(n, companies, treaties)
  b <- prod_fit(d)  # warm-up
  times <- numeric(repeats)
  for (r in seq_len(repeats)) {
    gc()
    times[r] <- system.time(b <- prod_fit(d))[["elapsed"]]
  }
  peak <- peak_rss_mb()  # the fits' peak, before summary
  c(bench_summary(b, n), list(time_s = median(times), times_s = times, peak_rss_mb = peak,
                              frame = "production", companies = companies, treaties = treaties),
    prod_summary_record(b))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  n <- as.numeric(args[1])
  num <- function(j, default) if (length(args) >= j) as.integer(args[j]) else default
  out <- prod_run(n, num(3, 3L), num(4, 100L), num(5, 1000L))
  write_json(out, args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)
  message(sprintf("mgcv n=%d time_s=%.3f peak_rss_mb=%.0f", n, out$time_s, out$peak_rss_mb))
}
