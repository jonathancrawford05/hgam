# Fit one of designs.py's sets with mgcv. Usage: Rscript fit_mgcv.R SET.json OUT.json [WORKERS] [SECONDS]
# mgcv 1.9-1 hangs or crashes R on a few of these designs, so each fit runs in a process of its own, which is stopped
# after SECONDS (30). gam.side takes its current default, with.pen = TRUE, as in oracle/make_fixtures.R.
suppressPackageStartupMessages({library(mgcv); library(jsonlite); library(parallel)})
a <- commandArgs(TRUE); workers <- if (length(a) > 2) as.integer(a[3]) else 4; limit <- if (length(a) > 3) as.numeric(a[4]) else 30
ns <- asNamespace("mgcv"); side <- get("gam.side", ns); formals(side)$with.pen <- TRUE
unlockBinding("gam.side", ns); assign("gam.side", side, ns)
one <- function(r) {
  d <- as.data.frame(lapply(r$data, function(v) as.numeric(unlist(v))))
  for (n in names(r$factors)) d[[n]] <- factor(unlist(r$factors[[n]]))
  family <- eval(parse(text = if (grepl("(", r$family, fixed = TRUE)) r$family else paste0(r$family, "()")))
  w <- character()
  m <- tryCatch(withCallingHandlers(gam(as.formula(r$formula), family = family, data = d, method = "REML"),
                                    warning = function(e) { w <<- c(w, conditionMessage(e)); invokeRestart("muffleWarning") }),
                error = function(e) conditionMessage(e))
  out <- list(id = r$id, warnings = I(unique(w)))
  if (is.character(m)) return(c(out, list(error = m)))
  p <- predict(m, se.fit = TRUE)
  c(out, list(eta = I(as.numeric(p$fit)), se = I(as.numeric(p$se.fit)), left = nrow(d) - sum(m$edf), sp = I(as.numeric(m$sp)),
              reml = as.numeric(m$gcv.ubre), conv = m$outer.info$conv))
}
guarded <- function(r) {
  job <- mcparallel(one(r)); v <- mccollect(job, wait = FALSE, timeout = limit)
  if (is.null(v)) { tools::pskill(job$pid, 9); return(list(id = r$id, warnings = I(character()), error = "stopped at the time limit")) }
  if (is.null(v[[1]]) || inherits(v[[1]], "try-error")) return(list(id = r$id, warnings = I(character()), error = "R crashed"))
  v[[1]]
}
fits <- mclapply(read_json(a[1]), guarded, mc.cores = workers, mc.preschedule = FALSE)
write_json(list(mgcv = as.character(packageVersion("mgcv")), fits = fits), a[2], auto_unbox = TRUE, digits = NA)
