# The large-frame benchmark of docs/PLAN.md ("0.2: speed and large data"), mgcv's side.
# Builds the synthetic frame of n rows that benchmarks/large_frame.py builds (the same values, bit for bit: only
# +, -, *, /, sqrt and floor on doubles, in the same order, with integers below 2^53 and constants written as
# ratios of integers), fits the exit formula with bam(discrete = TRUE, select = TRUE, nthreads = 1) and section 3's
# knots, and writes the JSON benchmarks/compare.py reads (the fields large_frame.py documents).
# Usage: Rscript benchmarks/large_frame.R N FILE [REPS]. Time with OPENBLAS_NUM_THREADS=1 and OMP_NUM_THREADS=1.
# oracle/make_fixtures.R (section 51) sources it with LARGE_FRAME_NO_MAIN set, for the functions only.
suppressPackageStartupMessages({library(mgcv); library(jsonlite)})
PRIME <- 67108859  # the largest prime below 2^26, so x * x stays below 2^53

mix <- function(x) ((x * x + 12345) %% PRIME * 48271 + 11) %% PRIME
hash <- function(i, k) mix(mix((i + k * 1000003) %% PRIME))

build_frame <- function(n) {
  i <- as.numeric(0:(n - 1))
  h <- lapply(1:9, function(k) hash(i, k))
  age <- 1 + (h[[1]] %% 9401) / 100
  year <- 1 + (h[[2]] %% 2001) / 100
  study <- (h[[3]] %% 1701) / 100 - 8.5
  high <- h[[4]] %% 2 == 1
  smoker <- h[[5]] %% 5 == 0
  expos <- 200 + h[[6]] %% 4801
  a <- age / 95
  q <- 2 / 10000 + 12 / 100 * (a * a * a)
  q <- q * (6 / 10 + 4 / 10 * year / (year + 3))
  q <- q * (1 + 1 / 10 * a * (year / 21))
  q <- ifelse(smoker, q * (18 / 10 - 6 / 10 * (a - 0.5)), q)
  q <- ifelse(high, q * (8 / 10), q)
  q <- q * (1 - 12 / 1000 * study)
  mu <- expos * q
  z <- (h[[7]] / PRIME + h[[8]] / PRIME + h[[9]] / PRIME - 1.5) * 2
  deaths <- floor(mu + z * sqrt(mu) + 0.5)
  deaths <- pmin(pmax(deaths, 0), expos)
  data.frame(AttdAge = age, PolYear = year, StudyYear_C = study,
             FaceSize = factor(ifelse(high, "High", "Low"), levels = c("Low", "High")),
             Smoke = factor(ifelse(smoker, "S", "NS"), levels = c("NS", "S")),
             ExposCnt = expos, DthCnt = deaths)
}

frame_check <- function(f) list(
  DthCnt = sum(f$DthCnt), ExposCnt = sum(f$ExposCnt), AttdAge_x100 = sum(round(f$AttdAge * 100)),
  PolYear_x100 = sum(round(f$PolYear * 100)), StudyYear_C_x100 = sum(round(f$StudyYear_C * 100)),
  FaceSize_High = sum(f$FaceSize == "High"), Smoke_S = sum(f$Smoke == "S"))

peak_rss_mb <- function() {  # VmHWM, the peak resident set size of this process (Linux)
  line <- grep("^VmHWM:", readLines("/proc/self/status"), value = TRUE)
  as.numeric(gsub("[^0-9]", "", line)) / 1024
}

my_knots <- list(PolYear = c(1, 2, 3, 5, 10, 21), AttdAge = c(1, 2, 4, 7, 14, 18, 24, 35, 50, 70, 85, 90, 95))
hgam_formula <- (DthCnt / ExposCnt) ~ FaceSize + Smoke + FaceSize:Smoke +
  s(AttdAge, k = 13, bs = "cr") + s(PolYear, k = 6, bs = "cr") + ti(AttdAge, PolYear, k = c(13, 6), bs = "cr") +
  s(FaceSize, AttdAge, bs = "sz", k = 13, xt = list(bs = "cr")) + s(Smoke, AttdAge, bs = "sz", k = 13, xt = list(bs = "cr")) +
  s(FaceSize, PolYear, bs = "sz", k = 6, xt = list(bs = "cr")) + s(Smoke, PolYear, bs = "sz", k = 6, xt = list(bs = "cr")) +
  s(AttdAge, by = StudyYear_C, k = 13, bs = "cr")

fit_frame <- function(f) bam(hgam_formula, family = binomial(link = "cloglog"), weights = ExposCnt, data = f,
                             knots = my_knots, method = "fREML", discrete = TRUE, select = TRUE, nthreads = 1)

sample_rows <- function(n) if (n < 1000) seq_len(n) else round(seq(1, n, length.out = 1000))

# The key-result fields of the JSON: structure, edf per term (parametric terms by term label), sp, and eta and se at
# the sampled rows (se from predict.bamd at the fit's own discretised covariates).
fit_fields <- function(b, f) {
  rows <- sample_rows(nrow(f))
  pr <- predict(b, se.fit = TRUE)
  edf_smooth <- sapply(b$smooth, function(sm) sum(b$edf[sm$first.para:sm$last.para]))
  edf_param <- sapply(split(b$edf[seq_len(b$nsdf)], b$assign), sum)[-1]
  edf <- as.list(c(setNames(edf_param, attr(b$pterms, "term.labels")),
                   setNames(edf_smooth, sapply(b$smooth, function(s) s$label))))
  list(n = nrow(f), converged = isTRUE(b$converged), labels = sapply(b$smooth, function(s) s$label),
       n_coef = length(coef(b)), n_sp = length(b$sp), edf = edf, sp = unname(b$sp), rows = rows,
       eta = as.numeric(b$linear.predictors[rows]), se = as.numeric(pr$se.fit[rows]), frame_check = frame_check(f))
}

if (!exists("LARGE_FRAME_NO_MAIN")) {
  args <- commandArgs(trailingOnly = TRUE)
  n <- as.numeric(args[1]); out <- args[2]; reps <- if (length(args) > 2) as.integer(args[3]) else 3L
  stopifnot(n >= 1, n < PRIME, n == floor(n))
  f <- build_frame(n)
  b <- fit_frame(f)  # warm-up
  times <- numeric(reps)
  for (r in seq_len(reps)) {
    t0 <- proc.time()[["elapsed"]]
    b <- fit_frame(f)
    times[r] <- proc.time()[["elapsed"]] - t0
  }
  write_json(c(list(side = "mgcv", version = as.character(packageVersion("mgcv")), r = R.version.string,
                    time_s = median(times), times_s = times, peak_rss_mb = peak_rss_mb()), fit_fields(b, f)),
             out, auto_unbox = TRUE, digits = NA, pretty = TRUE)
  cat(sprintf("mgcv n=%d time %.2f s, peak RSS %.0f MB\n", n, median(times), peak_rss_mb()), file = stderr())
}
