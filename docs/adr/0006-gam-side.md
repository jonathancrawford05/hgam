# ADR 0006: `ti()` columns that depend on the main effects stay in the model, as in mgcv since 1.9-2

Status: accepted, 2026-12-28.

## Context

`gam.setup` calls `gam.side` (mgcv.r), which looks for columns of a smooth that depend on lower-dimensional smooths of
the same covariates and deletes them. Its `with.pen` argument decides what counts as a dependence:

- `with.pen = FALSE`, the default up to 1.9-1: the design matrix alone. `ti(age, dur)` beside `s(age)` and `s(dur)` on
  a grid with gaps (issue ages 20 to 70 only) loses two columns, and the penalised model changes.
- `with.pen = TRUE`, the default since 1.9-2: the design augmented with a square root of the penalties. Only a
  direction that neither the data nor any penalty touches is a dependence. The same model keeps every column.

The change is in the source and `man/gam.side.Rd`, not in mgcv's ChangeLog. `gam.setup` passes no `with.pen`, so the
default decides. Polaris-re's ILEC trial compared hgam 0.5.0 with Ubuntu's mgcv 1.9-1 and reported this as an error
in hgam: up to 1.3 standard errors.

## Decision

- hgam follows the pinned version, 1.9-4. The columns stay.
- `gam.side` is not ported. What it deletes under `with.pen = TRUE` is a direction `v` with `X v = 0` and `S_j v = 0`,
  which `hgam.engine.gam_rank_pivot` already removes. The fitted model is the same; the full coefficient layout is
  one longer than mgcv's.
- A te or t2 beside another smooth of its covariates stays refused (`_refuse_te`): not measured here.

## Consequences

`make_fixtures.R` section 77 holds both cases: 77b, the grid with gaps, where nothing is deleted, and 77c, a design
where the current rule deletes one column. A local R older than 1.9-2 is given the newer default for those two fits
only; the pinned image runs them unchanged. A user comparing hgam with mgcv 1.9-1 or earlier on such a grid sees a
different model, and should update mgcv.
