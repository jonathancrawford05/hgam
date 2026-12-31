# The large-frame benchmark of docs/PLAN.md ("0.2: speed and large data"), mgcv's side.
# Usage: Rscript benchmarks/large_frame.R N FILE [REPEATS] [whole-years] [nthreads=K]
# Builds the frame benchmarks/large_frame.py builds (the same values: exact integer arithmetic in doubles below
# 2^53; %% on doubles is exact there), fits the exit formula with bam(discrete = TRUE, select = TRUE, nthreads = 1)
# and section 3's knots, and writes JSON: n, time_s (median of REPEATS = 3 fits after one warm-up), peak_rss_mb,
# edf per term, sp, and eta and se at rows round(seq(1, n, length = 1000)). Run with OPENBLAS_NUM_THREADS=1 and
# OMP_NUM_THREADS=1, as .github/workflows/bench.yml does. oracle/make_fixtures.R (section 51) sources this file for
# bench_frame_integers, bench_frame, bench_fit and bench_summary only; the main block runs only under Rscript.
suppressPackageStartupMessages({library(mgcv); library(jsonlite)})

bench_P <- 2147483647  # 2^31 - 1, prime
bench_streams <- list(age = c(3, 7, 48271), dur = c(5, 11, 16807), year = c(7, 13, 69621), face = c(11, 17, 39373),
                      smoke = c(13, 19, 40692), expo = c(17, 23, 40014), noise = c(19, 29, 48271),
                      u_hi = c(23, 31, 16807), u_lo = c(29, 37, 69621))
bench_hash <- function(i, s) {
  p <- bench_streams[[s]]
  (((i * i + p[1] * i + p[2]) %% bench_P) * p[3]) %% bench_P  # %% binds tighter than *
}
bench_div <- function(x, y) (x - x %% y) / y  # floor(x / y) for exact non-negative integers in doubles

# The frame's integer codes at 0-based row indices i (doubles holding integers).
bench_frame_integers <- function(i) {
  age <- 40 + bench_hash(i, "age") %% 3761
  dur <- bench_hash(i, "dur") %% 2001
  year <- bench_hash(i, "year") %% 18
  face <- bench_hash(i, "face") %% 2
  smoke <- as.numeric(bench_hash(i, "smoke") %% 5 == 0)
  expo <- 200 + bench_hash(i, "expo") %% 4801
  r1 <- bench_div(240000000 + age^3, 80000)
  smoke_num <- 7600 + smoke * (11400 - 2 * age)
  face_num <- 10000 - face * (3000 - dur)
  s2 <- 2 * year - 17
  r2 <- bench_div(r1 * smoke_num * face_num, 1e6) * (1000 + pmin(dur, 1000)) * (1000 - 6 * s2)
  r3 <- bench_div(r2, 1e6)
  expected <- expo * r3 * (900 + bench_hash(i, "noise") %% 201)
  u <- (bench_hash(i, "u_hi") %% 760000) * 2e6 + bench_hash(i, "u_lo") %% 2e6
  deaths <- bench_div(expected + u, 1.52e12)
  list(age = age, dur = dur, year = year, face = face, smoke = smoke, expo = expo, deaths = deaths)
}

# whole_years floors AttdAge and PolYear to whole years, as real experience data hold them (make_fixtures.R 55b).
bench_frame <- function(n, whole_years = FALSE) {
  z <- bench_frame_integers(as.numeric(0:(n - 1)))
  age <- 1 + (z$age - 40) / 40; dur <- 1 + z$dur / 100
  if (whole_years) { age <- floor(age); dur <- floor(dur) }
  data.frame(AttdAge = age, PolYear = dur, StudyYear_C = z$year - 8.5,
             FaceSize = factor(c("Low", "High")[z$face + 1], levels = c("Low", "High")),
             Smoke = factor(c("NS", "S")[z$smoke + 1], levels = c("NS", "S")),
             ExposCnt = z$expo, DthCnt = z$deaths)
}

bench_knots <- list(PolYear = c(1, 2, 3, 5, 10, 21), AttdAge = c(1, 2, 4, 7, 14, 18, 24, 35, 50, 70, 85, 90, 95))
bench_formula <- (DthCnt / ExposCnt) ~ FaceSize + Smoke + FaceSize:Smoke +
  s(AttdAge, k = 13, bs = "cr") + s(PolYear, k = 6, bs = "cr") + ti(AttdAge, PolYear, k = c(13, 6), bs = "cr") +
  s(FaceSize, AttdAge, bs = "sz", k = 13, xt = list(bs = "cr")) + s(Smoke, AttdAge, bs = "sz", k = 13, xt = list(bs = "cr")) +
  s(FaceSize, PolYear, bs = "sz", k = 6, xt = list(bs = "cr")) + s(Smoke, PolYear, bs = "sz", k = 6, xt = list(bs = "cr")) +
  s(AttdAge, by = StudyYear_C, k = 13, bs = "cr")
bench_fit <- function(d, nthreads = 1) bam(bench_formula, family = binomial(link = "cloglog"), weights = ExposCnt, data = d,
                             knots = bench_knots, method = "fREML", discrete = TRUE, select = TRUE,
                             nthreads = nthreads)

# R's round(seq(1, n, length = 1000)), 1-based.
bench_rows <- function(n) round(seq(1, n, length = min(1000, n)))

# Every term's edf: the smooths by label, then the parametric terms (as make_fixtures.R's bam_rank does).
bench_edf <- function(b) {
  e <- as.list(sapply(b$smooth, function(sm) sum(b$edf[sm$first.para:sm$last.para])))
  names(e) <- sapply(b$smooth, function(sm) sm$label)
  ep <- as.list(unname(sapply(split(b$edf[seq_len(b$nsdf)], b$assign), sum)[-1]))
  names(ep) <- attr(b$pterms, "term.labels")
  c(ep, e)
}

# Peak RSS (VmHWM) where /proc exists (Linux). Elsewhere (macOS) the current RSS from ps, a lower bound on the
# peak: mgcv's memory is reported, not gated.
peak_rss_mb <- function() {
  if (file.exists("/proc/self/status")) {
    s <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
    return(as.numeric(strsplit(trimws(sub("VmHWM:", "", s)), " +")[[1]][1]) / 1024)
  }
  as.numeric(trimws(system2("ps", c("-o", "rss=", "-p", Sys.getpid()), stdout = TRUE))[1]) / 1024
}

# The machine, the BLAS and the thread settings of this run, as large_frame.py's setup_record records hgam's.
# compare.py checks that both sides had the same machine and thread counts.
bench_setup <- function(nthreads = 1L) {
  cpu <- if (file.exists("/proc/cpuinfo")) grep("^model name", readLines("/proc/cpuinfo"), value = TRUE) else character(0)
  list(cpu = if (length(cpu)) trimws(sub("^[^:]*:", "", cpu[1])) else Sys.info()[["machine"]],
       cores = parallel::detectCores(), nthreads = nthreads,
       OPENBLAS_NUM_THREADS = Sys.getenv("OPENBLAS_NUM_THREADS"), OMP_NUM_THREADS = Sys.getenv("OMP_NUM_THREADS"),
       blas = basename(extSoftVersion()[["BLAS"]]))
}

# What both sides record about a fit of the n-row frame, apart from time and memory.
bench_summary <- function(b, n) {
  rows <- bench_rows(n)
  # predict.bam with no newdata re-runs discrete.mf on the model frame, so se is at the fit's binned covariates
  se <- as.numeric(predict(b, se.fit = TRUE)$se.fit)[rows]
  list(side = "mgcv", version = as.character(packageVersion("mgcv")), r = R.version.string, n = n,
       converged = isTRUE(b$converged), labels = sapply(b$smooth, function(s) s$label), n_coef = length(coef(b)),
       n_sp = length(b$sp), rank = b$rank, edf = bench_edf(b), sp = unname(b$sp), rows = rows,
       eta = unname(b$linear.predictors[rows]), se = se)
}

# summary.gam's deviance figures, which compare.py reports beside the key results (not gated): the residual and null
# deviance as the fit's path sets them (bam ignores the offset in the null), dev.expl and r.sq.
bench_deviance <- function(b) {
  s <- summary(b)
  list(deviance = b$deviance, null_deviance = b$null.deviance, dev_expl = s$dev.expl, r_sq = s$r.sq)
}

bench_run <- function(n, repeats = 3, whole_years = FALSE, nthreads = 1L) {
  d <- bench_frame(n, whole_years)
  b <- bench_fit(d, nthreads)  # warm-up
  times <- numeric(repeats)
  for (r in seq_len(repeats)) {
    gc()
    times[r] <- system.time(b <- bench_fit(d, nthreads))[["elapsed"]]
  }
  c(bench_summary(b, n), list(time_s = median(times), times_s = times, peak_rss_mb = peak_rss_mb(),
                              frame = if (whole_years) "whole_years" else "synthetic", setup = bench_setup(nthreads)),
    bench_deviance(b))
}

# The value of nthreads=K among the arguments, 1 without it.
bench_nthreads <- function(args) {
  given <- grep("^nthreads=[0-9]+$", args, value = TRUE)
  if (length(given)) as.integer(sub("nthreads=", "", given[1])) else 1L
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  n <- as.numeric(args[1])
  repeats <- if (length(args) >= 3) as.integer(args[3]) else 3L
  out <- bench_run(n, repeats, "whole-years" %in% args, bench_nthreads(args))
  write_json(out, args[2], auto_unbox = TRUE, digits = NA, pretty = TRUE)
  message(sprintf("mgcv n=%d time_s=%.3f peak_rss_mb=%.0f", n, out$time_s, out$peak_rss_mb))
}
