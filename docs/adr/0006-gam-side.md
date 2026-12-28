# ADR 0006: `gam.side` is ported with the default mgcv has had since 1.9-2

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

The current rule still deletes a column on some designs: for example `ti(x, z)` where `z` varies at one value of `x`
only, and `x` at one value of `z` only. hgam 0.5.0 kept the column and dropped a coefficient inside each fit
(`hgam.engine.gam_rank_pivot`). At given smoothing parameters that is the same model, but `initial.spg` sees one column
more than in mgcv, and its start can move by a decade, after which the search may stop elsewhere.

## Decision

- hgam follows the pinned version, 1.9-4. `hgam.engine.gam_side` ports `gam.side`, `fixDependence` and `augment.smX`
  with `with.pen = TRUE`, and runs where `gam.setup` runs it, before the starting values. The older rule is not offered.
- A deleted column is not in the model: not in `coef_full`, not in the coefficient names, not in `predict`'s design, as
  in mgcv.
- A redundant direction between smooths `gam.side` does not compare (`s(x)` beside `s(x, by=f)`) stays in the design
  and goes to the rank pivot, with its warning, as mgcv leaves it to `gdi1`.
- Deleting columns from a `t2` term is refused: mgcv cuts its prediction matrix separately. A te or t2 beside another
  smooth of its covariates stays refused (`_refuse_te`, `_refuse_t2`): not measured here.

## Consequences

`make_fixtures.R` section 77 holds both cases: 77b, the grid with gaps, where nothing is deleted, and 77c, three
designs where the current rule deletes one column. A local R older than 1.9-2 is given the newer default for those
fits only; the pinned image runs them unchanged. A user comparing hgam with mgcv 1.9-1 or earlier on such a grid sees a
different model, and should update mgcv.
