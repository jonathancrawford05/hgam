# ADR 0003: `m` on a `cr` smooth is accepted and has no effect, as in mgcv

Status: accepted, 2026-12-12 (docs/PLAN.md 0.3, slice 5, first step; gap 2 of the production formula).

## Context

The production formula writes `s(age, by = Smoke_o, bs = "cr", m = 1)` and the same on `duration`. hgam refused
`m=` on every smooth ("a non-default penalty order (m=) is not supported"). CLAUDE.md says never to accept and
ignore an argument; here the argument is ignored by mgcv itself.

In mgcv 1.9-4, `s()` (smooth.r) stores `m` in `p.order` without checking it.
`smooth.construct.cr.smooth.spec` (smooth.r) builds the basis from the knots and `bs.dim` alone and never reads
`object$p.order`; nothing downstream (`smoothCon`, `gam.setup`, `bam`'s discrete set-up, `Predict.matrix`)
reads `p.order` for a cr smooth. Other constructors (tp, ps, cp and more) do read it.

Measured: `make_fixtures.R` section 58c (`production_gaps.cr_m`): `smoothCon`'s `X` and `S`, and a fit's eta, are
identical with and without `m = 1` (differences 0). Section 65 (`cr_m`): a discrete, `select = TRUE` bam with
`m = 1` and `m = c(3, 2)` differs from the same fit without `m` by 0 in coefficients, eta and smoothing parameters.

## Decision

- `s(x, bs = "cr", m = ...)` is accepted when `m` is a numeric literal or `c()` of numeric literals, and changes
  nothing. Any other `m` expression is refused by name.
- `m=` stays refused on every other basis (`cs`, `tp`, `ts`, `ps`, `cc`, `re`, `fs`, `sz`) and on `ti`/`te`/`t2`,
  where mgcv either reads it or it is not yet held to a fixture.

## Consequences

Accepting `m` on cr is following mgcv, not ignoring the user: the fit is mgcv's fit. If a later mgcv version makes
the cr constructor read `p.order`, section 65's zero differences fail in the oracle job and this ADR is reopened.
