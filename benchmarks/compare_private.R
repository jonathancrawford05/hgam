# mgcv's side of benchmarks/compare_private.py (docs/PLAN.md "0.2: speed and large data", slice 8).
# Usage: Rscript benchmarks/compare_private.R FILE.csv OUT.json [REPEATS]
# Reads the exit formula's columns from the CSV, codes the factors with levels in C-locale order (as
# compare_private.py's read_csv does), refuses a missing value, fits the exit formula as large_frame.R does (median
# of REPEATS = 3 fits after one warm-up) and writes the record benchmarks/compare.py reads. Prints nothing from the
# data. oracle/make_fixtures.R (section 57) sources this file for private_read only; the main block runs only under
# Rscript.
suppressPackageStartupMessages({library(mgcv); library(jsonlite)})
if (!exists("bench_fit")) {
  script <- sub("^--file=", "", grep("^--file=", commandArgs(FALSE), value = TRUE))
  source(file.path(if (length(script)) dirname(script) else "benchmarks", "large_frame.R"))
}

private_numeric <- c("AttdAge", "PolYear", "StudyYear_C", "ExposCnt", "DthCnt")
private_factors <- c("FaceSize", "Smoke")

private_read <- function(path) {
  d <- read.csv(path, colClasses = "character", na.strings = character(0))
  missing <- setdiff(c(private_numeric, private_factors), names(d))
  if (length(missing)) stop(path, ": missing column(s) ", paste(missing, collapse = ", "), ".")
  for (name in c(private_numeric, private_factors))
    if (any(d[[name]] %in% c("", "NA"))) stop(path, ": column ", name, " has a missing value; it is refused.")
  out <- list()
  for (name in private_numeric) {
    x <- suppressWarnings(as.numeric(d[[name]]))
    if (!all(is.finite(x))) stop(path, ": column ", name, " has a value that is not a finite number.")
    out[[name]] <- x
  }
  for (name in private_factors)
    out[[name]] <- factor(d[[name]], levels = sort(unique(d[[name]]), method = "radix"))
  as.data.frame(out)
}

private_run <- function(path, repeats = 3) {
  d <- private_read(path)
  n <- nrow(d)
  b <- bench_fit(d)  # warm-up
  times <- numeric(repeats)
  for (r in seq_len(repeats)) {
    gc()
    times[r] <- system.time(b <- bench_fit(d))[["elapsed"]]
  }
  c(bench_summary(b, n), list(time_s = median(times), times_s = I(times), peak_rss_mb = peak_rss_mb(),
                              frame = "private"), bench_deviance(b))
}

if (sys.nframe() == 0L) {
  args <- commandArgs(trailingOnly = TRUE)
  repeats <- if (length(args) >= 3) as.integer(args[3]) else 3L
  write_json(private_run(args[1], repeats), args[2], auto_unbox = TRUE, digits = NA)
}
