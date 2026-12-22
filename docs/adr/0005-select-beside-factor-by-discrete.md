# ADR 0005: `select = TRUE` beside a two-level factor `by` is accepted in a discrete `bam`

Status: accepted, 2026-12-12 (docs/PLAN.md 0.3, slice 8; gap 5 of the production formula). Narrows ADR-258's
refusal; ADR-258 itself (recorded in polaris-re and in `_refuse_select_with_bare_and_factor_by`) stands elsewhere.

## Context

ADR-258 refused `select = TRUE` when a factor-`by` smooth shares its covariate with another smooth. Under hgam's
earlier REML outer search, a bare smooth beside the `by` smooth missed mgcv in 17 of 120 draws. The production
formula has exactly this shape: `s(age) + s(age, by = Smoke_o, m = 1)`, the same on `duration`, with
`bam(discrete = TRUE, select = TRUE)`. Since then the discrete path has been ported from `bgam.fitd` (bam.r), so
the old measurement does not apply to it.

Measured: `make_fixtures.R` section 70 (`select_factor_by_draws`) has 20 draws, each a 5000-row window of the
production frame. Each draw fits the production smooth structure (quasipoisson, offset, weights,
`scale = 1.25`), once with the ordered `Smoke_o` and once with the unordered `Smoke`. All 40 draws meet every
key-result gate (tier 1, mgcv 1.9.1). The largest differences were eta 2.3e-5, se 2.0e-8 relative, and per-term
edf 3.2e-3 of the gate.

## Decision

- In `bam(discrete = TRUE)` (and `gam(method = "fREML", discrete = True)`), `select = True` is accepted only in
  the setting section 70 measured. A covariate has one bare `cr` smooth and one `cr` smooth with a two-level
  factor `by`, ordered or not. Both smooths use the default `k = 10` and no shrinkage: `bs = "cs"` is built as
  `cr` with `shrink` and stays refused. The formula holds the factor's main effect, either that factor or one
  with the same codes, as production's `Smoke` beside `by = Smoke_o`. The family is quasipoisson. (Narrowed on
  the PR #122 review.)
- Everything else under ADR-258 stays refused by name: the REML `gam` path, whose outer search was not
  re-measured; a factor with more than two levels; a second factor-`by` smooth of the covariate; a `ti`; a
  non-`cr` or `cs` smooth; another `k`; no main effect; and another family.

## Consequences

The production formula fits. If a later change to the discrete fit moves any draw outside a gate, section 70's
test fails in the oracle job and this ADR is reopened. Widening the accepted set (more levels, the REML path)
needs its own draws first.

## Amendment 1 (2026-12-21): a grid of `k`, supplied knots and quasibinomial

PLAN 0.3.1, first item, widened by Jonathan on 2026-12-21. Production uses `k` other than 10 on these smooths
(finding 0006), outside the `k = 10` this ADR accepted, and supplied knots at `k = 10` were accepted without being
measured. `make_fixtures.R` section 70c (`select_factor_by_grid_quasipoisson`, `select_factor_by_grid_quasibinomial`)
repeats section 70's 20 windows, ordered and unordered `by`, over `k` 5 to 20 on all four smooths, with mgcv's default
knots and with supplied knots placed even, uneven (dense at the low end) and at quantiles, for quasipoisson/log (as
section 70) and quasibinomial/logit (`deaths / lives`, weights `lives`, scale estimated), plus four quasipoisson
settings at 9 and 11 mixed (the bare and by smooths of one covariate at different `k`, and the two covariates at
different `k`): 5,280 draws (tier 1, mgcv 1.9.1).

All 2,720 quasipoisson draws meet every key-result gate (largest eta 1.9e-5, se 4.3e-5 relative, per-term edf 2.9e-2
of the gate). Of the 2,560 quasibinomial draws, 2,530 meet every gate (largest eta 2.2e-5, se 3.2e-5, edf 5.5e-3 of
the gate) and 30 miss: all with uneven knots at `k` 13 to 20, in four of the 20 windows. In most of those mgcv's own fit
degenerates (eta near -260, per-term edf far above `k`) while hgam's performance iteration stops unconverged; in the
rest hgam stops unconverged a little away from mgcv.

The decision above now reads: the bare and by `cr` smooths of a covariate share one `k` from 5 to 20
(`_SELECT_FACTOR_BY_K`), or are the measured mixes of 9 and 11 under quasipoisson with default knots; knots are mgcv's
default or supplied; the family is quasipoisson/log or quasibinomial/logit, and under quasibinomial supplied knots are
accepted only up to `k = 12`, since the allowlist cannot tell uneven knots from others. Section 70 itself is unchanged
and reproduces byte for byte. Everything else stays refused, including `k` outside 5 to 20, other unequal `k`, other
links (cloglog) and quasibinomial with supplied knots above `k = 12`. The quasibinomial draws used an estimated scale,
because a fixed scale for quasibinomial is not ported (0.3.1 scope request, item 1).
