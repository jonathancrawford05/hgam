# Priorities

What this build optimises for, in order. When two rules pull against each other, the higher one wins.

1. **Alignment on key results.** hgam must reproduce what a user reads off an mgcv fit. Nothing else is traded
   for this.
2. **Build time and attention.** Reach the exit test in as few slices and as little of Jonathan's time as
   possible. This outranks everything below.
3. **Run time.** Ultimately at least as fast as mgcv on the same model. Measured from M3; not a gate before then.
4. **Everything else**: breadth beyond `docs/SCOPE.md`, internal elegance, exhaustive agreement on quantities
   nobody reads. Revisit after the exit test.

The aim is effective replication, not parity for its own sake.

## Key results and their gates

These are the quantities that gate a merge. Differences are against mgcv from the pinned oracle image.

| Quantity | Gate |
|---|---|
| Structure: term labels, coefficient counts, number of smoothing parameters | exact |
| Deterministic pieces: basis and penalty matrices, constraints, a fit at fixed smoothing parameters | 1e-8 relative |
| Linear predictor of a fitted model, smoothing parameters estimated | 1e-3 absolute, largest difference |
| Effective degrees of freedom, per term | 0.05 absolute or 1%, whichever is larger |
| Effective degrees of freedom, summed over the terms an unidentified direction runs through | 0.05 absolute or 1%, whichever is larger |
| Standard errors of the linear predictor | 1% relative |
| Smooth-term tests (`summary`): Ref.df | exact, except where mgcv's own rank is set by rounding (reported, not gated) |
| Smooth-term tests (`summary`): Chi.sq | 1% relative |
| Smooth-term tests (`summary`): p-value | 1e-3 absolute or 1% relative, whichever is larger |

The smooth-term rows record decisions already in force (PR #21, Q2 option (a); PR #23, option (a)).

### Run time and memory on large data (0.2, decided 2026-12-02, revised 2026-12-11 on PR #105)

Measured on the large-frame benchmark (`docs/PLAN.md`, "0.2: speed and large data"): the exit model on the
synthetic frame that both languages build from integer arithmetic, and on the same frame with ages and policy years
floored to whole years (`--whole-years`), on one GitHub-hosted `ubuntu-latest` runner class (4 vCPU, 16 GB). Both
sides run single-threaded BLAS and OpenMP.

| Quantity | Gate |
|---|---|
| Wall time of `hgam.bam(..., discrete=True, nthreads=1)`, default install (no `[fast]`), synthetic frame | at most 2.5 times `mgcv::bam(discrete = TRUE, nthreads = 1)` on the same frame, at every rung of the ladder both can fit, up to 30 million rows |
| Wall time, same call, whole-year frame | no slower than mgcv on the same frame, at every rung of the ladder (10^5 and up) both can fit |
| Peak resident memory of the hgam fit at 30 million rows, default configuration | 8 GB or less |
| Wall time of `hgam.bam(..., discrete=True, nthreads=4, kernel_all_rows=True)` with `[fast]`, synthetic frame, 10^6 and 10^7 rows | no slower than `mgcv::bam(discrete = TRUE, nthreads = 4)` on the same frame, BLAS on one thread on both sides (Jonathan, 2026-12-31) |
| `[fast]` and `kernel_all_rows=True` otherwise | not gated on time or memory; every key-result gate holds (CI's `test-fast` job) |
| Key results at every rung | the gates above, against mgcv's fit of the same frame |

Timing is judged on the median of three hgam / mgcv ratios, from three pairs of runs made in turn on one machine in
one `bench` job (finding 0005, section 1); each run is one timed fit after one warm-up. It is not a pull-request
gate (shared runners are noisy); it is a milestone gate, measured by the `bench` workflow. A slice is never held up
because one run was slower; the milestone is not done until the ladder meets the gate. A rung mgcv cannot fit on
the runner is measured for hgam alone. Frames below the ladder, such as aggregated experience data, are outside
this gate (`docs/DEFERRED.md`).

### The production specification (0.3, decided 2026-12-11 on PR #107)

Measured on the production-shaped synthetic frame (`docs/PLAN.md`, "0.3"), with the production formula as written:
`bam(discrete = TRUE, select = TRUE, scale = <fixed>)`, quasipoisson log link, an offset, prior weights, two random effects
(about 100 and 1000 levels). Same runner class and threading as above.

| Quantity | Gate |
|---|---|
| Key results at 10^5 rows (fixture) | every gate in this file, per-term edf and the smooth-term rows included, against mgcv with the same fixed scale |
| Key results at 10^6 and 9 x 10^6 rows | the same gates, against mgcv's fit of the same frame |
| Wall time at 10^6 and 9 x 10^6 rows, default install | at most 2.5 times mgcv on the same frame |
| Peak resident memory at 9 x 10^6 rows | 8 GB or less |
| Any term the compact design does not port, discrete fit | refused by name before any allocation that scales as n x p |

The 1e-3 gate reflects mgcv itself: on the same model its own `gam`, `bam` and `bam(discrete = TRUE)` differ by
1e-3 to 4e-2 on the linear predictor (`docs/findings/0001-mgcv-rust-check.md`). Tighter agreement than mgcv has
with itself is not a goal. Changing a gate is an "Always ask" item.

Where mgcv's default search stops short of its own optimum (a smoothing parameter on a flat REML ridge), a
fitted quantity at estimated smoothing parameters is gated against the mgcv fit made at the same `newton`
tolerance, at the same gate. A fit at the default tolerance is gated against mgcv's default fit. A fit at
`gam.control(newton = list(conv.tol = 1e-12))` is gated against mgcv refitted at that tolerance, where mgcv's own
tight score is not higher than its default score. The fixture records both mgcv fits and their REML scores, with no
hgam output in the R script. The gap between mgcv's two fits goes in `docs/DEFERRED.md`. (Decided on PR #51, option
(a). It replaces PR #12's option B, which gated every fit against the tight refit while hgam's outer search was not
mgcv's.)

Where a model is rank deficient and a redundant direction runs through several terms (a factor main effect
beside its `sz` smooths, or two `sz` smooths of one factor), those terms are gated on their summed edf, at the
same 0.05 absolute or 1%, and every other term keeps the per-term gate. The split of that sum between the terms is
not identified: mgcv's own split follows LAPACK's eigenvector basis inside a degenerate eigenspace. It is reported
as not identified, recorded in `docs/DEFERRED.md`, and not gated.

## What this means in practice

- **Stop at the gate.** Once a slice meets its gates, merge and move on. Do not spend a run closing a difference
  that is already inside its gate.
- **Record, do not chase.** A difference in a quantity that is not a key result (iteration counts, the REML score
  to the last digit, an intermediate matrix in a different but equivalent parameterisation) goes in
  `docs/DEFERRED.md` in one line and does not block.
- **Port the shortest path first.** Take the mgcv code path the exit test actually runs. Branches it does not
  reach raise `NotImplementedError` and wait.
- **Reuse before porting.** Where the moved engine already meets the gates, keep it. Re-port a piece only when it
  fails a gate.
- **Little ceremony.** A session log entry is five lines. An ADR is only for a decision a later session might
  reopen. No measurement reports, no restating of earlier results.
- **One benchmark, late.** From M3, time the exit-test model against mgcv once per milestone and record it. Tune
  only after the exit test passes, unless a slice is more than ten times slower than mgcv.
