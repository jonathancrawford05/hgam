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

## Amendment 1 (2026-12-21, revised 2026-12-22 on the PR #134 review): a grid of `k`, supplied knots and quasibinomial

PLAN 0.4.0 (planned as 0.3.1), first item, widened by Jonathan on 2026-12-21. Production uses `k` other than 10 on these smooths
(finding 0006), outside the `k = 10` this ADR accepted, and supplied knots at `k = 10` were accepted without being
measured. `make_fixtures.R` section 70c (`select_factor_by_grid_quasipoisson`, `select_factor_by_grid_quasibinomial`)
repeats section 70's 20 windows, ordered and unordered `by`, over `k` 5 to 20 on all four smooths:

- quasipoisson/log at `scale = 1.25` (as section 70), with mgcv's default knots and with supplied knots placed even,
  uneven (`seq(0, 1)^2`), denser (`seq(0, 1)^3`) and at quantiles, plus four settings at 9 and 11 mixed;
- quasipoisson/log with the scale estimated and default knots;
- quasibinomial/logit (`deaths / lives`, weights `lives`, scale estimated) with default knots and with supplied knots
  placed even, uneven and at quantiles.

Accepted, every draw meeting every gate (tier 1, mgcv 1.9.1): quasipoisson at the fixed scale with default knots (640
draws) and the mixes of 9 and 11 (160), and quasibinomial with default knots (640). The largest differences over
those 1,440 draws: eta 1.0e-5, se 3.2e-5 relative, per-term edf 9.2e-3 of its gate.

Refused, because some draws miss and nothing the allowlist can see separates them from the draws that pass:

- Supplied knots, both families. Quasipoisson at the fixed scale: 2 of 2,560 miss, both with denser knots (`k = 7`,
  where eta and se agree to 2e-6 but the edf of `s(age)` and its `by` smooth split differently with the same
  total, and `k = 12`, eta 2.9e-3, se 1.7%); even, uneven and quantile knots all pass. Quasibinomial: of 1,920
  draws (even, uneven, quantile), 30 miss (uneven, `k` 13 to 20, four windows). In 15 of those mgcv's own fit
  degenerates (absolute eta above 200); in the other 15 mgcv's fit is ordinary and hgam differs, reporting
  `converged = True` in 10 of the 30. The PR #134 review found further quasibinomial misses with denser knots at
  `k` 8, 10 and 12, mostly where mgcv's discrete fit diverges, and one quasipoisson miss with supplied knots and the
  scale estimated (`k = 16`). Supplied knots at `k = 10`, which this ADR accepted unmeasured, are refused from now.
- Quasipoisson with the scale estimated, default knots: 1 of 640 draws misses (`k = 12`, ordered `by`, eta 0.12).
  Section 70 measured the fixed scale only, so this too was accepted unmeasured at `k = 10` until now.

The decision above now reads: the bare and by `cr` smooths of a covariate share one `k` from 5 to 20
(`_SELECT_FACTOR_BY_K`), or are the measured mixes of 9 and 11 under quasipoisson; mgcv's default knots; and
quasipoisson/log at a fixed `scale` or quasibinomial/logit (`_SELECT_FACTOR_BY_SCALES`). Section 70 itself is
unchanged and reproduces byte for byte. Everything else stays refused, including `k` outside 5 to 20, other unequal
`k`, other links (cloglog), supplied knots and quasipoisson with an estimated scale. Production passes its own knots,
so its formula still needs `allow_unverified_select=True`, as in 0.3.0. A fixed scale for quasibinomial is not ported
(0.3.1 scope request, item 1).
