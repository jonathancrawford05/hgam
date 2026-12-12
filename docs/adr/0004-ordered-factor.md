# ADR 0004: an ordered factor is `Factor(..., ordered=True)`, ported as a smooth's `by` only

Status: accepted, 2026-12-12 (docs/PLAN.md 0.3, slice 5, second step; gap 6 of the production formula).

## Context

The production formula writes `s(age, by = Smoke_o, bs = "cr", m = 1)` with `Smoke_o` an R ordered factor. In
mgcv 1.9-4, `smoothCon`'s factor-`by` branch (smooth.r) runs `if (is.ordered(by) && length(lev) > 1) lev <-
lev[-1]`: there is no smooth for the first level, and each other level gets the usual by-smooth (its sum-to-zero
constraint kept, label `s(age):Smoke_oS`). Nothing else in `smoothCon`, `gam.setup` or `bam`'s discrete set-up treats
an ordered `by` differently (`by.level` is set as for any factor by). Elsewhere R codes an ordered factor with
`contr.poly` (`model.matrix`), which hgam does not port.

hgam had no ordered factor type. Its columns are NumPy arrays or `hgam.frontend.api.Factor`, and core dependencies
are NumPy and SciPy only, so a pandas `Categorical(ordered=True)` cannot be the API.

## Decision

- `Factor` gains `ordered: bool = False`, R's `factor(values, levels, ordered = TRUE)`. No new type and no new
  dependency.
- As a smooth's factor `by`, an ordered `Factor` expands as `smoothCon` does: one by-smooth per level but the
  first (after `drop.unused.levels`, as `model.frame` drops them before `smoothCon` sees the factor). A one-level
  factor (ordered or not) is refused earlier with `HgamValidationError` ("factor ... has 1 level(s); mgcv needs at
  least 2"), so the `len(levels) > 1` guard that mirrors mgcv's `length(lev) > 1` is not reached.
- Anywhere else (a parametric term, the factor of `re`, `fs` or `sz`) an ordered `Factor` is refused by name: R
  codes it with `contr.poly`, which is not ported.
- An ordered categorical from another library (an object whose `ordered` or `dtype.ordered` is `True`) stays
  refused, now with a pointer to `Factor(..., ordered=True)`, so it is never read as an unordered factor.

## Consequences

`make_fixtures.R` section 66 (`ordered_by`) holds the expansion to mgcv in a REML `gam` and a discrete `bam`, fit and
predict. `contr.poly` for a parametric ordered factor would be a separate slice with its own fixture.
