# Plan

About 40 pull-request-sized slices. The slice counts are rough estimates.

| Milestone | What | Slices |
|---|---|---|
| M0 Scaffold | This repository; then move the verified engine across from polaris-re | 2 |
| M1 gam core | `gam.setup`, `gam.fit3`, `newton`, REML, the derivative code (`gdi.c`) | 12 |
| M2 Bases | The remaining bases and constructions, user-supplied knots | 10 |
| M3 bam | `bgam.fitd` in full, `discrete.mf` with R's random number stream, `XWXd` | 8 |
| M4 Inference | `predict`, `vcov`, `summary`, `gam.check` (done for the exit fit, 2026-11-17) | 5 |
| Packaging | Documentation, first release | 3 |

## Order of work from here (Jonathan, 2026-11-17)

1. **Finish the initial scope.** That is the exit model end to end: the exit test (done) and M4 on that fit,
   namely `predict` (done), `summary` (parametric table done; smooth-term table and its p-values), `vcov` and
   `gam.check`.
2. **Confirm it.** When the last M4 item merges, the next development run starts no new work. It opens a pull
   request that changes only the routine files and lists, under "Questions for Jonathan", each item of step 1 with
   its test, fixture and measured numbers against its gate in the pinned image, what is still in
   `docs/DEFERRED.md`, and any strict xfail or refusal the exit model can reach. Widening starts only after
   Jonathan confirms on that pull request.
3. **Widen to the rest of `docs/SCOPE.md`**, one construct per slice, each held to an mgcv fixture as before.
   Default order, by what hierarchical models reach for first: factor `by`, `fs`, `re`, `te` and `t2`; then the
   bases `tp`, `ts`, `cs`, `ps`, `cc`; then the families gaussian, poisson, Gamma and the quasi families on `gam`
   and on discrete `bam`. For each, first measure what the moved engine already does against a fixture; port only
   what misses a gate.
   Before the bases, two follow-ups from PR #48 (Jonathan's decision, 2026-11-21), in this order:
   - **(c) `gam.control(newton = list(conv.tol = ))`** as a user-facing option on `gam(method="REML")`, default
     unchanged at mgcv's 1e-6. Held to section 27d3's tight refit (`conv.tol = 1e-12`). One slice.
   - **(b) Port mgcv's `newton` (gam.fit3.r).** The re-port trigger below now applies: 27d3 misses the predict gate
     on the search. Split into slices. Done when 27d3 meets every gate against mgcv's default fit and the
     `select=TRUE` refusal for t2 in a REML gam is lifted.
     First slice (2026-11-21): the port, opt in as `newton_select_lambdas(iteration="mgcv")`, held to section 27e;
     27d3 meets every gate against mgcv's default fit through it. Second slice (2026-11-22, Jonathan chose PR #51
     Q1 option (a)): the port is `fit_engine_gam`'s default and the refusal is lifted; done. The ridge cases are
     gated like for like. Next: the bases (`tp` first).
   `tp`: one covariate measured in a REML gam (section 28, 2026-11-22) and in discrete bam (section 30, 2026-11-28);
   numeric and factor `by=` on tp (section 31, 2026-11-28).
   `ts`: REML gam (with and without select) and discrete bam (section 32, 2026-11-29).
   `cs`: REML gam (with and without select) and discrete bam (section 33, 2026-11-29, PR #61; the basis is gated
   in either order of its null pair, Jonathan's Q1 option (a)).
   `ps`: REML gam (with and without select) at m = c(2, 2) (section 34, 2026-11-29); discrete bam (sections 34d-e,
   2026-11-29). `m=` is refused; `by=` (section 44) and supplied knots (section 47) are ported.
   `cc`: REML gam (with and without select) (section 35, 2026-11-29); discrete bam (sections 35d-e, 2026-11-29).
   `by=` (section 45) and supplied knots (section 46) are ported. The bases are done; next: the families, gaussian first.
   gaussian (identity): REML gam measured with no change; discrete bam ports `bgam.fitd`'s additive,
   scale-estimated branch (section 36, 2026-11-29). poisson is already held on both paths (sections 2, 28c, 30).
   Gamma(log): REML gam (section 37, 2026-11-30), with `fix.family.ls`'s Gamma `ls` and the scale profiled;
   Vp now uses the Fisher weights, as gdi1's `rV` does. Gamma(log) in discrete bam (sections 37c-d, 2026-11-30):
   `bgam.fitd`'s non-additive, scale-estimated branch. quasipoisson (section 38, 2026-11-30): REML gam measured with
   no change; discrete bam on the same branch as Gamma. quasibinomial/logit (section 39, 2026-11-30): the same, with
   binomial's `mustart`. Gamma(inverse), R's default link (section 40, 2026-11-30): both paths; the REML P-IRLS
   starts from `mustart` for that link. Gamma(identity) (section 41, 2026-11-30): both paths, the same start; all of
   R's Gamma links are ported. Numeric and factor `by=` on ts (section 42, 2026-11-30): both paths, no engine
   change. On cs (section 43, 2026-11-30): both paths; the null pair's order moves mgcv's own eta by 5.4e-4 there.
   On ps (section 44, 2026-11-30): both paths, `build_python_ps_term` gains tp's by handling. On cc (section 45,
   2026-11-30): both paths, `build_python_cc_term` the same; `by=` is ported on every basis in scope. Supplied knots on cc
   (section 46, 2026-11-30): a range placed with the data, or k values as given. On ps (section 47, 2026-11-30): a
   range the knots are spaced over, or k + 4 values as given. On tp and ts (section 48, 2026-11-30): the basis is
   built on the knots (`tprs_setup`'s knot and `pure_knot` branches); supplied knots reach every basis in scope.
   Step 3 is done.
4. **Packaging** (documentation, first release) comes after the widening, unless Jonathan asks for it sooner.
   First step (2026-11-30): README.md's usage section, run and held to mgcv by `tests/test_readme.py` (section 50).
   The release: Jonathan chose GitHub tag plus PyPI (PR #82, option (b), 2026-12-01); version, changelog and the
   release workflow are in the release PR (2026-12-01), and Jonathan pushes the tag `v0.1.0`.

## 0.3: the production specification ("slice 7", Jonathan, 2026-12-11)

Jonathan decided on PR #107 (2026-12-11): this comes before threads and the fair benchmark (now 0.6). His answers
there: the formula in his gap report is the one to gate, all smooths `cr`; production has prior weights beside
the offset; about 100 companies and a little over 1000 treaties; 8 GB memory; run time within 2.5 times mgcv.

0.2.0 is released. Jonathan's validation script (`validate_gammi.py`, his own machine, his own data; nothing from it
is in this repository) tried the production mortality formula on 8,953,783 rows. It listed six gaps and then
stopped with `MemoryError: Unable to allocate 77.7 GiB for an array with shape (8953783, 1164)`. 0.3 makes that
formula fit as written, held to mgcv, at that size.

### What the failure was (read from the code, 2026-12-11)

`compact_design` (`hgam.frontend.discrete_design`) ports only `cr`, `ti` on `cr`, `sz` and factor terms, and a
numeric `by` on `cr` only. For any other term (here `s(company, bs="re")` and `s(company_treaty, bs="re")`) it
raises, `bam_fit._compact_or_none` returns `None`, and the fit falls back to the dense n x p design. With two random
effects of about a thousand levels between them, p = 1164 and the dense design is 8.95e6 x 1164 x 8 bytes = 77.7 GiB.
The silent fallback is the first thing to fix: a discrete fit must never allocate an n x p design it cannot hold.
Even with the memory solved, the chunked dense X'WX costs n p^2 per call, about 1.2e13 flops at this size, which is
minutes per call and hours per fit. Random-effect blocks need mgcv's indexed accumulation (`XWXd` treats an `re`
term as an ordinary margin whose X is the identity on its levels: its own block is a diagonal summed over levels,
its block against a smooth is one pass over the rows).

### The gaps, checked against mgcv 1.9.1 (2026-12-11, a 2000-row synthetic frame, tier 1; slice 1 and slice 5's ADR
record these as fixtures, the `cr` / `m` equality above all, since it skips a port)

| # | Production term | hgam today | mgcv | Work |
|---|---|---|---|---|
| 0 | any term `compact_design` does not port, in `bam(discrete = TRUE)` | dense n x p fallback, out of memory | indexed marginals | `re` in the compact design; refuse instead of a dense design past a memory budget |
| 1 | `Pfd_NTelite_Eff + Pfd_NTpref_Eff + Pfd_TBpref_Eff` (numeric slopes) | ported: `gam` (section 63), discrete `bam` (section 64) | `model.matrix` columns; in discrete bam a numeric parametric margin | port, `gam` and compact design |
| 2 | `s(x, by = Smoke_o, m = 1)` on `cr` | `m=` refused | `cr` ignores `m`: the fit with `m = 1` equals the default to 0 in eta | accept `m` on `cr` exactly as mgcv does (ADR: mgcv ignores it); on `tp`, `m = 1` changes the fit (eta 4.9e-2) and is a separate port, needed only if production uses `tp` |
| 3 | `s(company, bs = "re", by = prefWO)` | `by=` on `re` refused | `X` times the numeric `by`, label `s(company):prefWO` | port, `gam` and compact design |
| 4 | `bam(scale = disp_grain)`, quasipoisson | `scale=` refused | fixed scale: `scale.estimated` FALSE, the fREML criterion at known phi | port `bgam.fitd`'s `scale > 0` branch and `gam`'s known-scale REML; `summary`, `vcov`, `predict` use it |
| 5 | `select = TRUE` with `s(x)` beside `s(x, by = factor)` | ported for discrete `bam` (section 70, 40 of 40 draws); `gam` REML still refused (ADR-258) | fits | re-measure on today's ported searches (`bgam.fitd` for bam, mgcv's `newton` for gam); lift where none miss |
| 6 | `Smoke_o` ordered, in `by=` | refused | an ordered `by` drops its first level: one "difference" smooth, `s(x):Smoke_oS` | port `smoothCon`'s ordered-by branch (an ordered factor as a parametric main effect, `contr.poly`, stays refused unless production needs it) |
| 7 | prior weights beside `offset(log_exposure_adj)`, discrete | ported (section 69) | fits | port `discrete.mf`'s parametric-frame handling of offset and weights together |

Gaps 3, 4, 5 and the numeric slopes already work in mgcv's discrete `bam` on that frame (checked: `bam(y ~ f + z +
s(x, bs = "cr"), discrete = TRUE)` and `bam(..., s(g, bs = "re", by = w), family = quasipoisson, discrete = TRUE,
scale = 1.7)` fit, with `scale.estimated = FALSE`).

### Definition of done

1. **The production formula fits as written** through `hgam.bam(..., discrete=True, select=True, scale=...)`, with
   no term dropped or rewritten, on a synthetic frame shaped like the production data (below).
2. **Held to mgcv** at fixture size (10^5 rows, `make_fixtures.R`): every key result at its gate in
   `docs/PRIORITIES.md`, including per-term edf and the smooth-term tests, with the scale fixed as production fixes
   it.
3. **At full size** (9 x 10^6 rows, the production frame's size, `benchmarks/`): the run-time and memory gates for
   0.3 in `docs/PRIORITIES.md`, and every key result at its gate against mgcv on the same frame.
4. **Jonathan's own run:** `validate_gammi.py` on his data, run on `0.3.0rc1` from PyPI (`pip install
   hgam==0.3.0rc1` in his work environment), reports no gaps and fits; he records the margins against his R fit
   on the 0.3 confirmation pull request (as for 0.2: margins only, never data).
5. **Released:** 0.3.0 is the same code as rc1 once item 4 passes; any gap is fixed in rc2. The final release is
   a small pull request (version `0.3.0`, heading `## 0.3.0`, Jonathan's margins in finding 0006) and the tag
   `v0.3.0`. (Amended by Jonathan on PR #131, 2026-12-13: a release candidate first.)

**Status (2026-12-17): done.** Item 4: Jonathan's rc1 run on production data, on the exact frame mgcv fitted,
meets every key-result gate (eta 2.1e-8, coefficients 3.4e-8, edf and log10(sp) to 4 d.p., 1.50x mgcv's time;
finding 0006), with `allow_unverified_select` because production's `k` is 9 and 11. Item 5: 0.3.0 from rc1's
code; Jonathan tags `v0.3.0`. Follow-ups for 0.3.1 (released as 0.4.0, Jonathan, 2026-12-23,
because they add API and change results): section 70's draws at `k = 9` and `k = 11`, widening ADR
0005's allowlist where every draw passes; `bam`'s null deviance as mgcv computes it (finding 0006). First follow-up,
widened by Jonathan on 2026-12-21 to a grid of `k` and knots for both families, done 2026-12-21 and revised
2026-12-22 on the PR #134 review: section 70c; the allowlist takes `k` 5 to 20 with default knots for
quasipoisson at a fixed scale and quasibinomial, where every one of the 1,440 accepted draws meets every gate;
supplied knots and quasipoisson with an estimated scale miss in places and are refused, so production (its own
knots) still needs `allow_unverified_select` (ADR 0005, amendment 1); `hgam.bam` takes `allow_unverified_select`. Second
follow-up done 2026-12-21: the null deviance on each path, `r.sq` and the benchmarks' deviance rows, held to
section 73.

**Stop rules.** Port only what the production formula uses: no `tp` with `m = 1` unless production uses `tp`, no
`contr.poly` unless production has an ordered parametric main effect, no `re` with more than one variable. Do not
tune past the gates. A gap that cannot be closed after one honest attempt at mgcv's path goes to Jonathan.

### The production-shaped benchmark frame

`benchmarks/production_frame.py` and `production_frame.R` build the same frame from integer arithmetic, as
`large_frame` does, with the production formula's columns: `Smoke` (factor) and `Smoke_o` (the same, ordered),
three numeric `Pfd_*_Eff` covariates with few unique values, `log_Face_C`, `age`, `duration`, the `ti` margins
`AA`, `Dur`, `log_Face_Ct`, `company` and `company_treaty` factors (defaults 100 and 1000 levels, configurable), `prefWO` numeric,
`exposure_adj` and `log_exposure_adj`, and a quasipoisson death count. Each script fits the production formula with
`bam(discrete = TRUE, select = TRUE, scale = disp_grain)` and writes the JSON `benchmarks/compare.py` reads.

### Slices

1. **Measure and guard** (done 2026-12-11: guard PR #108; frame, fixture section 58 and finding 0006 PR #109). The production-shaped frame and formula in both languages, with mgcv's fit at 10^5 and
   10^6 recorded (tier 1), and hgam's list of refusals on it. In the same slice: `fit_engine_bam` refuses (by name,
   with the estimated size) instead of building a dense n x p design above `CHUNK_BYTES`-scale memory, so a term
   `compact_design` does not port fails fast rather than allocating 77.7 GiB.
2. **`re` in the compact design** (first step, the design held to mgcv, done 2026-12-11; second step, the indexed X'WX, done 2026-12-11, 10^6 in about 19 s against mgcv's 20.0 s; third step, `predict` on the compact design, done 2026-12-11. Slice 2 is done). An `re` term as one factor margin (`smooth.construct.re.smooth.spec`'s
   `tensor.smooth.spec` branch as bam builds it), with its X'WX blocks by indexed accumulation: the `re` x `re`
   block as a sum over levels and `re` x other blocks in one pass over rows. mgcv has no `re`-specific branch: the
   margin's X is the identity on its levels, and the diagonal block comes from `XWXd`'s general `i==j && si==1`
   "just accumulate diagonal" path (`src/discrete.c`, mgcv 1.9-1, lines 1008 and 1144). Held to
   `mgcv:::XWXd` on a fixture with two `re` terms, and to the dense path at 1e-12. Measure one fit with p of about
   1200 at 10^6.
3. **Numeric `by` on `re`** (gap 3), in `gam` and the compact design (first step, `gam`, the dense predict and the compact design held to section 61, done 2026-12-11; second step, `predict.bamd` on the compact design held to section 62 and measured at 10^5 / 10^6 (finding 0006), done 2026-12-11. Slice 3 is done).
4. **Numeric parametric terms** (gap 1), in `gam` and the compact design (`terms2tensor`'s numeric margins) (first step, `gam` and its predict held to section 63, terms ordered by degree held to section 63b, done 2026-12-12; second step, the compact design and `predict.bamd` held to section 64, done 2026-12-12. Slice 4 is done).
5. **Ordered factor `by`** (gap 6) and **`m` on `cr`** (gap 2): `smoothCon`'s ordered branch; `m` accepted on `cr`
   because mgcv's `cr` constructor never reads it (an ADR records that, with the fixture showing equal fits).
   (First step, `m` on `cr`, ADR 0003, section 65, done 2026-12-12; second step, `Factor(..., ordered=True)` as a
   smooth's `by`, ADR 0004, section 66, done 2026-12-12. Slice 5 is done.)
6. **Fixed scale** (gap 4): `bgam.fitd`'s and `gam`'s known-scale branches; `summary`, `vcov` and `predict` use
   the fixed scale. Held to mgcv fits with `scale` fixed, for quasipoisson and gaussian.
   (First step, discrete quasipoisson `bam(scale=)`, section 68, done 2026-12-12.)
7. **Offset with prior weights** (gap 7): `discrete.mf`'s parametric frame carrying both; held to a discrete `bam`
   fixture with both.
   (Done 2026-12-12, section 69: a formula offset sits before `(weights)`, an `offset=` argument after it;
   `predict` ignores an `offset=` argument, as mgcv does. Slice 7 is done.)
8. **`select = TRUE` beside a factor `by`** (gap 5): re-run ADR-258's draws on today's searches, ordered `by`
   included; lift the refusal where no draw misses, keep it (with the numbers) where one does.
   (Done 2026-12-12, section 70: on `bgam.fitd`, 40 of 40 draws (ordered and unordered two-level `by`) meet every
   gate, so `bam(discrete=TRUE)` accepts a bare `cr` smooth beside one two-level factor-`by` `cr` smooth. The
   REML `gam` path, more levels, a second `by` and `ti` stay refused (not re-measured). Slice 8 is done.)
9. **The production formula end to end** (first step found 2026-12-12: a factor `by` on `cr` is not in the compact
   design, so at 10^5 the fit is refused by the dense-design guard; port it first. First step done 2026-12-12,
   section 71: the fit at 10^5 now runs on the compact design, 37.4 s. Second step done 2026-12-12: eta, se,
   edf and structure at 10^5 meet their gates against 58b. Third step done 2026-12-12, section 72: `recov`'s `re`
   branch and bam's `b$R`; the `summary` rows meet every gate at tier 3. Fourth step done 2026-12-12: the ladder,
   tier 1, one thread: 10^6 2.08x mgcv, every gate met; 9 x 10^6 key results and memory (5597 MB) met, time 2.62x, a
   miss (finding 0006). Fifth step done 2026-12-12: the indexed X'WX's sparse scatter without a per-chunk sort or
   copy, bit-identical; ladder rerun, tier 1, one thread: 10^6 1.57x, 9 x 10^6 2.07x (1022 / 495 s), 5570 MB, every
   gate met. Sixth step done 2026-12-12: the `re` by block in the indexed accumulation; 10^6 1.47x, 9 x 10^6 621 s,
   1.50x against the fastest mgcv run (414 s), every gate met. Seventh step done 2026-12-12: `compare.py` gates the
   smooth-term rows; tier 1, 10^6 1.14x, 9 x 10^6 0.86x, Ref.df and non-`re` Chi.sq met, `re` rows reported until
   mgcv runs in the pinned image. Eighth step done 2026-12-12: `bench.yml`'s `frame: production` input runs the
   production frame on both sides, so Jonathan's dispatch gates the `re` rows in the pinned image): the 10^5 fixture at every gate, the ladder at 10^6 and 9 x 10^6 against
   mgcv, `validate_gammi.py`'s gap list empty on the synthetic frame, then Jonathan's own run, the 0.3.0 changelog
   and version. Ninth step 2026-12-13: Jonathan's `bench` dispatch at `cc7f09e`, tier 3: 10^6 1.77x, 9 x 10^6 1.08x, 5720 MB, every gate met (finding 0006); `0.3.0rc1` in the changelog and `__version__`, `release.yml` publishes a pre-release version as a GitHub pre-release (Jonathan, PR #131). Items 4 (Jonathan's `validate_gammi.py` run on rc1) and 5 (0.3.0 from rc1) follow.

Expected size: 9 to 13 pull requests. Slices 3 to 7 are independent of each other and of slice 2 for `gam`;
slice 2 is the one that unblocks the fit at full size.

## 0.2: speed and large data (Jonathan, 2026-12-02; done 2026-12-11, PR #105)

**Done.** Every item of the definition of done below holds under the gates as revised on PR #105
(`docs/PRIORITIES.md`; finding 0005):
- Ladder at `016fd24`: synthetic frame 1.09, 0.47 and 1.24 at 10^5, 10^6 and 10^7 (limit 2.5); hgam alone at
  3 x 10^7, 7807 MB (limit 8192); whole years 0.17 at 10^7.
- No regression: every fixture test passes.
- Real data: Jonathan's ILEC runs on PR #105.
- Release: changelog and version 0.2.0. Jonathan pushes tag `v0.2.0` when #105 merges.
- Slice 6 (threads) was not done: finding 0004 is for 0.6 (planned as 0.3, renumbered on PR #107, on 2026-12-23 and on 2026-12-26), with finding 0005's one-machine time gate.

0.1.0 is released. 0.2 makes the discrete `bam` path fit at the size Jonathan's real models have, about 30 million
rows, at least as fast as mgcv and inside a fixed memory budget, without moving any key result.

### Where it starts (measured 2026-12-02, Jonathan's session, 4 vCPU, `OPENBLAS_NUM_THREADS=1`)

The exit frame tiled to n rows (so the binned values stay those of section 3), `hgam.bam(..., discrete=True,
select=True)`:

| n | time | peak RSS |
|---|---|---|
| 4 000 | 0.9 s | 0.11 GB |
| 40 000 | 3.2 s | 0.23 GB |
| 400 000 | 33 s | 1.0 GB |

Both grow linearly, about 80 microseconds and 2.2 KB a row. Extrapolated to 30 million rows: about 40 minutes and
about 66 GB, so the fit does not run on a 16 GB machine. A profile at 200 000 rows puts 54% of the time in
`bam_fitd._weighted_cross_products` (a dense X'WX over all n rows, 31 calls) and 23% in `np.unique`'s sort inside
`compress_covariates`. The cause is structural: hgam's discrete path builds the full n x p design, where mgcv
keeps only the binned marginal designs and an index per row and forms X'WX, X'Wz, X beta and the diagonal of X V X'
from those (`XWXd`, `XWyd`, `Xbd`, `diagXVXd` in discrete.c, called from `bgam.fitd` in bam.r).

### Definition of done

0.2 is done when all of these hold, and then the work stops:

1. **The ladder.** On the large-frame benchmark (below), at n = 10^5, 10^6, 10^7 and 3 x 10^7, `hgam.bam(...,
   nthreads=1)` meets the run-time and memory gates in `docs/PRIORITIES.md` ("Run time and memory on large data"),
   measured by the `bench` workflow at tier 3, and every key result meets its gate against mgcv's fit of the same
   frame at every rung.
2. **No regression.** Every existing fixture test still passes, and the exit test's margins do not grow.
3. **Real data.** Jonathan runs `benchmarks/compare_private.py` (and its R counterpart) on his own data on his own
   machine. It prints only gate margins, times and peak memory, never data. He records the outcome on the 0.2
   confirmation pull request, as on PR #32. No real data enters the repository, as CLAUDE.md requires.
4. **Released.** `CHANGELOG.md` has a 0.2.0 section, `hgam.__version__` is 0.2.0, and Jonathan pushes tag `v0.2.0`.

**Stop rules.** Do not tune past the gates. A slice that meets the gates on the ladder ends the speed work, even if
a profile shows more to gain. Anything slower than mgcv on a model outside the ladder goes in `docs/DEFERRED.md`
with its numbers. Multi-threading (slice 6) is done only if the ladder misses the time gate on one thread. If mgcv
itself cannot fit a rung on the runner (memory or the 6-hour job limit), that rung is measured for hgam alone and
compared at the largest rung both can fit; say so on the pull request and in the findings, do not stop.

### The large-frame benchmark (contract the slices build to)

- `benchmarks/large_frame.py --n N --out FILE` and `Rscript benchmarks/large_frame.R N FILE` build the same frame:
  the exit model's columns (`DthCnt`, `ExposCnt`, `AttdAge`, `PolYear`, `FaceSize`, `Smoke`, `StudyYear_C`) from
  exact integer arithmetic in doubles (below 2^53), as README's frame does (section 50). Each fits the exit formula
  with `bam(discrete = TRUE, select = TRUE)` and the section 3 knots, and writes JSON with: `n`, `time_s` (median of
  three fits after one warm-up), `peak_rss_mb`, `edf` per term, `sp`, and `eta` and `se` at rows
  `round(seq(1, n, length = 1000))` (1-based, the same rows on both sides).
- `benchmarks/compare.py HGAM.json MGCV.json` checks the key-result gates and the time and memory gates and prints a
  table; it exits non-zero on a miss.
- Both scripts time with single-threaded BLAS and OpenMP (`OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, which
  `bench.yml` sets for every job), so the one-thread gate compares like with like.
- `.github/workflows/bench.yml` (merged with this plan) runs both on `workflow_dispatch` with an input `n`, in the
  pinned oracle image for mgcv and on `ubuntu-latest` for hgam, then runs `compare.py` and writes the table to the job
  summary. It never runs on pull requests; a slice that needs a tier-3 number asks for a dispatch under "Questions
  for Jonathan", or records the tier-1 number and leaves the tier-3 run to the milestone.
- Fixture sections in `oracle/make_fixtures.R` keep using small frames; nothing larger than 10^5 rows is committed.

### Slices

Each is one pull request with the usual review. Ported functions name their mgcv counterpart and are held to mgcv;
pieces that only restructure hgam's own arithmetic are held to hgam's current dense path at 1e-8 relative, which is
already held to mgcv.

1. **Measure** (done 2026-12-02, tier 1 table in finding 0003). `benchmarks/large_frame.py`, `large_frame.R` and `compare.py` as above; `docs/findings/0003-large-frame.md`
   with the starting table for both sides at 10^5 and 10^6 (tier 1), and the hgam profile. No engine change.
2. **`Xbd`** (done 2026-12-02, section 52, `tests/test_discrete_ops.py`). Port `Xbd` (X beta from the marginal designs and row indices, including tensor products and `by`
   columns) as `hgam.engine.discrete_ops.xbd`. Its R wrapper is `Xbd(X, beta, k, ks, ts, dt, v, qc, drop, lt)`
   (misc.r, mgcv 1.9-4) over the C code in discrete.c; `XWXd`, `XWyd` and `diagXVXd` have their wrappers in
   misc.r too. Held to the dense `X @ beta` at 1e-8 on the exit model and to a fixture from mgcv's own
   `mgcv:::Xbd` called on a `bam(discrete = TRUE)` fit's `Xd`, `kd`, `ks`, `ts`, `dt`, `v`, `qc` (and `drop`, `lt`
   where the fit sets them).
3. **`XWXd` and `XWyd`.** (3a done 2026-12-02: hgam's own compact design, `compact_design`, held to section 52a,
   `tests/test_discrete_design.py`. 3b done 2026-12-02: `xwxd` / `xwyd` in `hgam.engine.discrete_ops`, held to
   section 53, `tests/test_discrete_xwxd.py`; `bam_fitd` not yet switched. 3c tried 2026-12-02: slower than
   dense X'WX at 10^5 and 10^6, not merged; finding 0003. Redo decided on PR #89: chunked dense X'WX by
   default, compact where unique index pairs are few. 3c step 1a done 2026-12-03: `bam_fitd` takes the compact
   design, X'WX / X'Wz by `CompactDesign.cross_products` in cache-sized blocks; X beta still `x @ coef` (`xbd`
   2.5x slower at 10^6, finding 0003); the n x p design is still built (step 1b). 3c step 1b, first part,
   done 2026-12-04: the rank pivot (TSQR of X N, `CompactDesign.r_factor`) and per-term edf (chunked X'WX) no longer
   read the n x p design; it is still built and used for X beta (step 1b's rest). 3c step 1b done 2026-12-04: the discrete fit never forms the n x p design (penalties on `mf0`, held to section 54; X beta by `Xbd`); peak RSS at 10^6 761 MB against 3401 MB. Step 2 measured 2026-12-04: `xwxd` is 2.7 to 3.1 times slower than the chunked products at every share of unique pairs down to 0.0002 (10^6 and 10^7, finding 0003), so the choice is always chunked; summing weights over distinct index rows is step 3a (Jonathan's option (c) on PR #93), done 2026-12-04: the fit's X'WX, X'Wz and X beta run on the distinct rows where at most 0.9 of rows are distinct; one fit on the integer frame at 10^5 5.5 s against 7.3 s. A Numba `XWXd` kernel measured 2026-12-04 (`benchmarks/xwx_kernel.py`, finding 0003): 1.2 to 2.4x faster than chunked on one thread, 1.7 to 4.6x on four, 14 to 23x on the integer frame with the row reduction; step 3b, Numba in the optional extra `fast` (approved on PR #93). Step 3b done 2026-12-05: with `hgam[fast]` the fit's X'WX / X'Wz are `xwxd` / `xwyd` through compiled loops (`hgam.engine._xwxd_numba`); one fit at 10^6, whole years 20.1 s against 25.1 s, synthetic 88.4 s against 85.8 s with 232 MB more peak memory (finding 0003).) Port both; `bam_fitd` uses them instead of `_weighted_cross_products`, and the discrete
   fit stops materialising the n x p design. Every discrete fixture test and the exit test pass with margins no
   larger than before. Measure the ladder at tier 1 to 10^6.
4. **`diagXVXd` and chunked predict.** Standard errors of eta without the dense design, and `predict` on large new
   data in chunks. After this slice no step of the discrete fit or its predict holds an n x p array. Measure peak
   memory to 10^7 at tier 1 if the machine allows. (Step 1 done 2026-12-05: `diagxvxd` in `hgam.engine.discrete_ops`
   and `CompactDesign.diag_xvx`, held to section 56, `tests/test_discrete_diagxvxd.py`. Step 2 done 2026-12-05: discrete `predict` through `newdata`'s compact design (`predict.bamd`), `tests/test_predict_bamd.py`; at 10^6 new rows 10.7 s and 177 MB against 35.7 s and 2052 MB. Measured 2026-12-05 at 10^7 (finding 0003, "Slice 4"): `diag_xvx` now by chunked dense rows (54x faster than NumPy `diagxvxd`); predict 92 / 176 s, peak 2.7 / 2.9 GB; fit peak 6.0 / 5.9 GB (whole years / synthetic), which puts the 8 GB gate at 3 x 10^7 at risk. mgcv's discrete predict does not chunk rows. Fit memory, first step done 2026-12-05: term states on `mf0`'s rows, fit peak at 10^7 3.2 GB on both frames (was 6.0 / 5.9); projected 9.7 GB at 3 x 10^7, still above the gate. Second step done 2026-12-06: the same values from fewer n-vectors (binned covariates from `mf0` and `k`, P-IRLS vectors and binomial deviance in place); fit peak at 10^7 2.8 / 2.7 GB, projected 8.5 / 8.2 GB at 3 x 10^7, still above the gate. Third step done 2026-12-06: `k` as int32 without per-call copies; fit peak at 10^7 2.6 GB on both frames, measured 7720 MB at 3 x 10^7 on the whole-year frame (tier 1), inside the 8192 MB gate. Fourth step done 2026-12-06: the gate's own number, `large_frame.py`'s `peak_rss_mb` at 3 x 10^7 (whole years, tier 1), was 8422 MB on main; float64 columns borrowed instead of copied, 7278 MB, inside the gate, results unchanged.)
5. **Compression.** `compress_covariates` on large n: replace the full sort where mgcv's `compress.df` does not need
   one, held to the existing compression fixtures exactly. Only if slice 4's profile shows it above 20% of the time. (Done
   2026-12-10 on Jonathan's decision on PR #105: `_unique_rows` without the n x 1 `axis=0` sort or per-row text, and no
   third call. Compression at 10^7 went from 250 s to 20 s, and results are identical; finding 0003, "Slice 5".)
6. **Threads.** Only if the ladder misses the time gate on one thread: split the row loops of slices 2 to 4 across
   `nthreads` (mgcv parallelises `XWXd` with OpenMP the same way). Results identical to one thread at 1e-12.
7. **Tier-3 ladder.** Jonathan dispatches `bench` at 10^5, 10^6, 10^7 and 3 x 10^7; the findings file records the
   table. Gaps go back to slice 5 or 6, or to `DEFERRED.md` under the stop rules.
8. **Real data and 0.2.0.** `benchmarks/compare_private.py` and its R counterpart (reads a CSV or Parquet path from
   the command line, prints margins only), the 0.2.0 changelog and version, and the confirmation question for
   Jonathan. He runs the script locally, answers on the pull request, merges and tags. (First step done 2026-12-06:
   `compare_private.py` and `compare_private.R` read a CSV, held to `make_fixtures.R` section 57. Parquet waits:
   it needs a reader that is not a dependency. Second step 2026-12-06: the 0.2.0 changelog and version, and the
   question to Jonathan on its pull request. Done 2026-12-11: the ladder and own-data reruns recorded in
   finding 0003.)

Expected size: 6 to 8 pull requests, slices 5 and 6 only if measured to be needed.

## 0.5: smoothing-parameter uncertainty held to mgcv (Jonathan, 2026-12-26)

Polaris-re is deleting its own copy of the engine, and with it the only mgcv comparisons of three quantities the
engine still computes here. Jonathan (2026-12-26) made them 0.5.0, together with `Vc` for discrete bam:

1. mgcv fixtures and tests for a REML gam's `Vc`, the REML score's Hessian and d(eta)/d(log sp) (done 2026-12-26,
   section 75; it found and fixed two errors).
2. `Vc` for a discrete bam: `bgam.fitd`'s correction (bam.r), replacing the refusal (done 2026-12-26, section 76).
3. Release: version 0.5.0 and the changelog (prepared 2026-12-26); Jonathan merges and tags `v0.5.0`.

Threads and the fair benchmark move to 0.6.

0.5.1 (prepared 2026-12-28, Jonathan's go): the start of a rank-deficient REML gam and the port of `gam.side`
(PR #141, section 77), with the size of the `cs` order dependence corrected. Jonathan merges and tags `v0.5.1`.

## 0.6: threads and a fair benchmark (Jonathan, 2026-12-11; planned as 0.3 on PR #106, renumbered on PR #107, on 2026-12-23 and on 2026-12-26)

Jonathan decided on PR #107 (2026-12-11) that the production specification comes first, as 0.3; this milestone
is 0.6 and starts when 0.5.0 is released (Jonathan, 2026-12-23: the 0.3.0 follow-ups add API
and change results, so they ship as 0.4.0). Its memory gate (7000 MB at 3 x 10^7, the synthetic frame) is separate
from 0.3's (8 GB at 9 x 10^6, the production frame); both hold once 0.6 is done.

0.2.0 is released. 0.6 takes the speed items 0.2 deferred: a `bench` that times both sides on one machine,
`nthreads` that really threads the discrete fit (finding 0004), more memory headroom at 3 x 10^7, and the `X beta`
excess. The 0.2 gates stay. 0.6 adds a multi-thread gate and tightens the default path's memory at the top rung.

### Where it starts (0.2.0's final ladder at `016fd24`, tier 3 unless stated)

- One thread, defaults: synthetic frame 1.09 / 0.47 / 1.24 of mgcv's time at 10^5 / 10^6 / 10^7. At 3 x 10^7 hgam
  alone: 1082 s and 7807 MB, about 5% under the 8192 MB gate (mgcv killed on the runner). Whole years at 10^7: 0.17.
- The `[fast]` kernel on every row at 10^7 (dispatched as `extras=fast distinct_share=1.0`, the path
  `kernel_all_rows=True` now takes): 454 s against 659 s on the default path, at 4301 against 2524 MB.
- mgcv's 10^7 fit took 341, 498 and 716 s on three runners, because `bench` runs the two sides as separate jobs
  (finding 0005).
- Profile at 10^7, tier 1, one thread (finding 0003): X'WX 605 s, X beta 145 s (mgcv's `Xbd` 56 s), factor
  encoding 34 s.
- `nthreads` caps only BLAS today (`hgam.frontend.threads`).

### Definition of done

0.6 is done when all of these hold, and then the work stops:

1. **One-machine benchmark.** `bench` runs mgcv (the pinned image, through `docker run`) and hgam on one runner,
   alternating three pairs, and judges time on the median of the three per-pair ratios (finding 0005's design). The
   0.2 time gates are re-measured under it and still hold.
2. **Threads.** `hgam.bam(..., nthreads=k)` runs the `XWXd` term-pair sub-blocks on a thread pool with the `[fast]`
   kernel, blocks of rows without it (Jonathan, 2026-12-31: threads in both installs), and predict's `diag_xvx` in row
   blocks (finding 0004). Results are identical to `nthreads=1`: tested at
   1e-12, with exact equality reported.
3. **A four-thread rung.** New `docs/PRIORITIES.md` row: `hgam.bam(nthreads=4)` with `[fast]` and
   `kernel_all_rows=True`, against `mgcv::bam(nthreads=4)`, with BLAS on one thread on both sides (Jonathan,
   2026-12-31; planned as four, which mgcv's help for `bam` advises against), no slower on the synthetic frame at
   10^6 and 10^7, measured by the one-machine `bench` with a new `nthreads` input. Every key-result gate holds.
4. **Memory headroom.** Peak resident memory of the default fit at 3 x 10^7 is 7000 MB or less, about 15% under the
   8192 MB gate, which stays as it is. Results unchanged.
5. **X beta.** Port `Xbd`'s structure for X beta only if a tier-1 profile after slice 3 still shows X beta above
   10% of a one-thread fit at 10^7. Held to the dense `X @ beta` at 1e-8 and to the existing `Xbd` fixture
   (`make_fixtures.R` section 52).
6. **No regression.** Every fixture test passes. The 0.2 one-thread gates hold: synthetic within 2.5x, whole years
   no slower, 8192 MB at 3 x 10^7.
7. **Released.** `CHANGELOG.md` has a 0.6.0 section, `hgam.__version__` is 0.6.0, and Jonathan pushes tag `v0.6.0`.

**Stop rules.** Do not tune past the gates. A thread count other than 1 never changes a result. If the four-thread
rung misses after slice 3, record the numbers and ask Jonathan before trying anything else. If mgcv cannot fit a
rung on the runner, measure that rung for hgam alone. Anything outside these items goes in `docs/DEFERRED.md`.

### Slices

Each slice is one pull request with the usual review. Tier-3 numbers come from `bench` dispatches, which the
development session starts when a slice needs them (Jonathan, 2026-12-31).

1. **One-machine `bench`.** One job: mgcv through `docker run` on the pinned image, alternated with hgam three times;
   `compare.py` judges time on the median per-pair ratio. Keep the `n`, `whole_years`, `extras` and
   `distinct_share` inputs. At 3 x 10^7 mgcv is left out from the start and hgam is timed alone, three times: three
   pairs there would not fit the 6-hour job limit, and mgcv was killed on the runner after 1 h 27 m in 0.2's final
   ladder (the stop rule above). Re-measure the 0.2 ladder under it, so later slices start from a fair baseline.
   (Built 2026-12-31: `benchmarks/pairs.py` runs the pairs and `bench.yml` calls it. The ladder
   under it: finding 0003, "The 0.2 ladder on one machine".)
2. **Memory at 3 x 10^7.** Profile the default fit's peak (tier 1, `tracemalloc` and sampled RSS, as in finding
   0003) and cut it to 7000 MB or less without changing results. (Built 2026-12-31: 6538 MB at tier 1; finding 0003,
   "fifth step". Tier 3: 6571 MB.)
3. **Threads (finding 0004).** A thread pool over the `XWXd` sub-blocks, ordered by cost as mgcv does; row blocks for
   `diag_xvx`; `nthreads` wired through `bam()`. Identity tests against `nthreads=1`. Measure 1, 2 and 4 threads at
   tier 1, and peak memory at 3 x 10^7 with threads on. (Built 2026-12-31; finding 0004, "As built". Four threads take
   59% of one thread's time at 10^6 on the default install and 46% with `[fast]` on every row, bit for bit the same.)
4. **The four-thread rung.** A `bench` input `nthreads` that sets both sides (hgam's `nthreads`, mgcv's `nthreads`,
   and `OPENBLAS_NUM_THREADS` / `OMP_NUM_THREADS`), defaulting to 1. Propose the PRIORITIES row from item 3 for
   Jonathan to approve, then ask him to dispatch 10^6 and 10^7 at 4 threads. (Built 2026-12-31 with BLAS on one thread
   on both sides instead of four: mgcv's help for `bam` advises against `nthreads` above 1 beside a BLAS with threads
   of its own, so four and four would have slowed mgcv. Jonathan approved the row with that wording: "Add the limit".
   The dispatch is `extras=fast,threads`, `distinct_share=1.0`, `nthreads=4`, and `compare.py` gates it. Tier 3:
   0.78 at 10^6 and 0.88 at 10^7.)
5. **X beta**, only under item 5's condition. (Met: 18% of a one-thread fit at 10^7. Built 2026-12-31: `tensor_xb` forms
   blocks of rows; finding 0003, "X beta in blocks of rows".)
6. **Release.** Final ladder at the release head (one thread, defaults, 10^5 to 3 x 10^7; whole years at 10^7; four
   threads at 10^6 and 10^7), CHANGELOG, version 0.6.0. Jonathan tags. (Prepared 2026-12-31. Every gate met; finding
   0003, "The 0.6.0 ladder".)

0.6.1 (prepared 2027-01-01, Jonathan's go): REML gams whose mean is far from 1, or whose smoothing parameter is below
0.01, no longer stop with an error (PR #149, section 78). Jonathan merges and tags `v0.6.1`.

After 0.6.1 (Jonathan, 2027-01-01): a warning for very small grids whose fit leaves nothing to estimate the scale from
(section 79, finding 0007), and a correction to 0.6.1's changelog.
Then "Recover all five" (Jonathan, the same day): the usable fits 0.6.1 had lost (section 80).

0.6.2 (prepared 2027-01-01, Jonathan's go): both of these (PRs #151 and #152). Jonathan merges and tags `v0.6.2`.
Then "Fix the bam error" (Jonathan, 2027-01-01): `bam` and a singular `X'WX + S` (section 81, PR #154).
Then "Fix small-data bam next" (Jonathan, 2027-01-02): `Sl.initial.repara` and the penalties' ranks (section 82).

Expected size: 5 or 6 pull requests, slice 5 only if measured to be needed.

## M0, second slice: move the engine (done 2026-11-15)

The starting point is the engine in `jonathancrawford05/polaris-re`: about 9,700 lines in 27 files
under `src/polaris_re/analytics/gam_*.py` and `src/polaris_re/gam/`. It depends on polaris-re only
through `core.exceptions` and `core.verification`. Leave behind the conformance harness modules
(`*_conformance.py`, `gam_stage_a.py`, `real_data_trial.py`), the older `experience_gam*.py` model,
and the dashboard helpers. Bring the tests that exercise what moves.

Six functions there were ported from mgcv source and move as they are, each gaining its
counterpart line: `bam_fitd`, `_fit_chol`, `initial_log10_lambda_from_xx_diag`,
`compress_covariates`, `default_m`, `_tero`.

## After the move

Replace re-derived pieces with direct ports where they differ from mgcv's own path, starting with
the outer smoothing-parameter search, where the old engine recorded disagreements on flat criteria.

- Outer smoothing-parameter search (done 2026-11-16): the moved Newton search meets the gates on
  `gam_binomial_cloglog_ti_reml` and `gam_poisson_offset_reml` (`tests/test_gam_reml_fixtures.py`), so
  mgcv's `newton` is not ported. Re-port it only if a later fixture fails a gate on the search.
- User-supplied knots for cr smooths and ti margins (done 2026-11-16, an M2 item the exit test needs):
  `tests/test_cr_knots.py`, `gam_binomial_cloglog_knots_reml`.
- The sz basis with a cr base, `s(f, x, bs="sz", xt=list(bs="cr"))` (done 2026-11-16, M2, the exit test needs it):
  `tests/test_sz_basis.py`, `gam_binomial_cloglog_sz_reml`.
- A factor main effect beside sz smooths of that factor, the exit formula's rank-deficient shape (fixtures and gates
  done 2026-11-16): `tests/test_rank_deficient_sz.py`,
  `gam_binomial_cloglog_f_sz_reml`, `gam_binomial_cloglog_two_sz_reml`. Structure, eta, se, uninvolved edf and the
  summed edf of the involved terms meet their gates. The per-term split inside the involved terms is not
  identified and not gated (Jonathan's decision on PR #8; `docs/DEFERRED.md`).
- `select=TRUE` with sz smooths (done 2026-11-16): `tests/test_sz_basis.py` (null-space penalty vs `smoothCon(...,
  null.space.penalty=TRUE)`), `gam_binomial_cloglog_sz_select_reml`.
- A numeric `by` on a cr smooth, the exit formula's `s(AttdAge, by = StudyYear_C)` (done 2026-11-16):
  `tests/test_cr_by_numeric.py`, `gam_binomial_cloglog_by_numeric_reml` (eta gated against mgcv at a tight newton
  `conv.tol`, Jonathan's decision on PR #12), `gam_binomial_cloglog_by_numeric_select_reml`.
- `select=TRUE` on the factor + sz rank-deficient shapes (done 2026-11-16): `tests/test_rank_deficient_sz.py`,
  `gam_binomial_cloglog_f_sz_select_reml`, `gam_binomial_cloglog_two_sz_select_reml`. The null-space penalties make
  the fit full rank in mgcv and hgam, so every term meets the per-term edf gate.
- `bam(method="fREML", discrete=TRUE)` on cr + ti and on sz, with and without `select=TRUE` (done 2026-11-16, the
  first `discrete.mf` step of M3): `tests/test_bam_discrete_fixtures.py`, section 12. Covariates are binned per
  variable by `compress.df` before the fit (`discretise_frame`); without it hgam matched mgcv's `discrete = FALSE` bam
  (8e-9) and missed its discrete bam (eta 4.0e-3).
- `bam(discrete=TRUE, select=TRUE)` on a factor beside its sz smooth and on a numeric `by` (done 2026-11-16):
  `tests/test_bam_discrete_fixtures.py`, section 13. Full rank with select in mgcv and hgam; every term, the factor
  included, meets the per-term edf gate.
- The exit formula on `bam(discrete=TRUE, select=TRUE)` (done 2026-11-16): `tests/test_bam_discrete_fixtures.py`,
  section 14, section 3's frame (n = 4000) and knots. Full rank in mgcv and hgam; eta 1.1e-4, se 2.6e-4 relative,
  per-term edf (the three parametric terms included) 2.2e-3. What remains for the exit test is the entry points.
- The exit test passes (done 2026-11-16): `hgam.bam` / `hgam.gam` forward to the front end, the response
  `DthCnt / ExposCnt` is evaluated as `model.frame` does, and `tests/test_exit.py` fits `hgam_formula` as written on
  section 14's data and meets every gate (strict xfail lifted).
- M4, `predict` on new data from a discrete fit (done 2026-11-16): `GamFit.predict` re-bins new data as `predict.bamd`
  does; `tests/test_predict_bam.py`, section 15. Next: `summary`.
- M4, `summary`, first step (done 2026-11-16): the parametric table of `summary.gam` on a discrete fit;
  `tests/test_summary_bam.py`, section 16.
- M4, discrete bam's constraint rows (done 2026-11-17, Q1 option A of PR #21): R's RNG and `discrete.mf`'s padded
  frame ported (`hgam.frontend.r_rng`, `discrete_model_frame`, ADR 0002, section 17); the intercept meets its gate
  (4.8e-7) and the strict xfail is lifted. Next: the smooth-term table of `summary.gam`.
- M4, `summary` smooth-term table, first step (done 2026-11-17, PR #23): `reTest` / `recov` / `mroot` give Chi.sq (all
  eight exit smooths, 1.7e-6) and Ref.df (exact on five; three sz terms reported, not gated: option (a)).
- M4, `summary` smooth-term p-value, first step (done 2026-11-17, PR #25): `psum.chisq`, Davies' `davies.c` and `liu2`
  ported (`hgam.frontend.davies`, `tests/test_psum_chisq.py`, section 19).
- M4, `summary` smooth-term p-value wired (done 2026-11-17, PR #26): `re_test` returns `reTest`'s p-value and
  `summary()` reports it; exit fit 3.2e-7 at most (`tests/test_summary_bam.py`, section 16). `summary` is done for the
  exit fit.
- M4, `vcov` (done 2026-11-17, PR #27): `GamFit.vcov(freq=, dispersion=)` and `GamFit.coefficient_names` port `vcov.gam`;
  exit fit Vp diagonal 8.3e-6, Ve 8.7e-5 relative, names exact (`tests/test_vcov_bam.py`, sections 20 and 20b). `vcov` is done
  for the exit fit (Vc refused for a discrete fit).
- M4, `gam.check`, first step (2026-11-17, open): `k.check` (plots.r) as `GamFit.k_check(data, seed=)`, one-covariate
  smooths and the factor NA; exit fit k', edf and NA exact or in gate, k-index 6.8e-10, p exact under R's draws
  (`tests/test_k_check_bam.py`, section 21). Second step (2026-11-17): the tensor branch, so the exit fit's ti row has
  k-index (1.3e-10 relative) and p (exact); `k.check` is done for the exit fit.
- M4, `gam.check` report (done 2026-11-17): `GamFit.gam_check(data, seed=)` gives what `gam.check` prints for the discrete
  fit (method, optimizer, `outer.info` grad and Hessian, model rank, the k table after `qq.gam`'s ten draws), plots not
  ported; rank 132 / 132 exact, k table exact (`tests/test_gam_check_bam.py`, section 22). **M4 is done for the exit fit.**
- Widening, factor `by` on cr (done 2026-11-17): `s(x, by=f, bs="cr")` measured against mgcv with no engine change:
  basis vs `smoothCon` 1.7e-14, structure and coefficient names exact, eta 5.7e-7 (REML gam) and 1e-13 (discrete bam,
  with and without `select=TRUE`), se 5.6e-4, edf within 2.3e-4 of the gate's width, predict on new data 1.2e-13
  (`tests/test_cr_by_factor.py`, section 23). An ordered factor is refused. Next: `fs`.
- Widening, `fs` on cr, first step (2026-11-17): the basis. `nat.param` (type 1) and `smooth.construct.fs.smooth.spec`
  ported (`hgam.engine.gam_basis_fs`), held to `smoothCon` and `PredictMat` at 2.4e-14 up to column signs and the order
  of the two null-space columns (`tests/test_fs_basis.py`, section 24). `gam()` still refuses `bs="fs"`. Next: the fit.
- Widening, `fs` on cr, second step (2026-11-17): the REML gam fit. `s(x, f, bs="fs", xt="cr", k=)` (either order,
  factor found by type) through `gam(method="REML")`: structure, names and full rank exact, eta 1.1e-4, se 4.3e-4
  relative, edf 1.3e-3 of the gate width, predict on new data 1.1e-4 (`tests/test_fs_fit.py`, section 24b); beside a cr
  smooth of x or a factor main effect, every gate met (section 24c). Refused:
  `discrete=True` (bam's tensor-like fs margins), `select=True`, `by=`, `m=`, the default tp base. Next: fs in
  discrete bam.
- Widening, `fs` on cr, third step (2026-11-17): discrete bam. The term is built on `discrete.mf`'s `mf0` (`P` and
  penalty scaling over its rows, margins compressed in written order): eta 6.1e-14, se 3.7e-14, `P` 1.3e-14,
  predict on new data 6.3e-14, summary's Ref.df exact and Chi.sq 3e-14, both written orders (`tests/test_fs_fit.py`,
  section 24d). Next: `select=TRUE` with fs.
- Widening, `fs` on cr, fourth step (2026-11-20): `select=TRUE`. smoothCon's `null.space.penalty` `need.full` branch
  adds nothing to fs (its penalties sum to full rank; mgcv's fit equals the `select=FALSE` one), and neither does
  `null_space_penalty`; the refusal is dropped. REML gam eta 1.1e-4, se 4.3e-4; discrete bam eta 6.1e-14; beside
  `s(x, bs="cr")` (whose null-space penalty is added) eta 2.9e-5, se 4.4e-4, edf 1.6e-2 of the gate width
  (`tests/test_fs_fit.py`, section 24e). `fs` on cr is done. Next: `re` beside fs and in discrete bam.
- Widening, `re` (2026-11-20): `s(g, bs="re")` measured against mgcv with no code change, beside a cr smooth and
  beside fs, as a REML gam and a discrete bam (section 25, `tests/test_re_fit.py`): structure, rank and names exact,
  eta at most 1.6e-5, se 7.2e-4 relative, edf 5.2e-3 of the gate width, predict on new data eta 2.7e-5, se 3.5e-4.
  `summary`'s smooth-term row beside an re term stays `None` (`recov`'s re branch, DEFERRED). Next: `te` on cr.
- Widening, `te` on cr, first step (2026-11-20): the basis. `hgam.engine.gam_basis_te` ports
  `smooth.construct.tensor.smooth.spec`'s te branch (margins by `smooth.construct`; cr's `noterp` skips `np`),
  `tensor.prod.model.matrix`, `tensor.prod.penalties`, smoothCon's scaling and whole-term constraint, and
  `Predict.matrix.tensor.smooth`. Two and three margins (section 26, `tests/test_te_basis.py`): structure exact, X, S
  and PredictMat at most 1.6e-14 relative. `gam()` still refuses te. Next: the te REML fit (section 26b).
- Widening, `te` on cr, second step (2026-11-20): the REML fit. `te(x, z, k=)` parsed and built as
  `TermSpec(basis="te")` (section 26b, `tests/test_te_fit.py`): `te(x, z, k=c(5, 4))` eta 3.0e-4, se 2.0e-3, edf
  1.4e-2 of the gate width; `f + te(x, z)` eta 4.9e-6, se 2.5e-3; predict on new data within gate; structure, rank and
  names exact. Refused by name: select=TRUE, discrete bam, te beside another smooth of its covariates (gam.side). Next:
  te in discrete bam (section 26c).
- Widening, `te` on cr, third step (2026-11-20): discrete bam. `tero` reorders te as ti (keeping the kind),
  `discrete.mf` compresses each margin covariate, and the term is built on `mf0` (`te_basis(frame=)`: knots, penalty
  scaling and constraint over its rows, design by `Predict.matrix.tensor.smooth` at the binned data). Section 26c,
  `tests/test_te_fit.py`: eta 1.5e-13, se 7.5e-14, edf 3.9e-6 of the gate width, predict on new data 6.2e-13, the
  constraint `C Z` 1.1e-15 (over the data rows it misses by 0.23); structure, rank and names exact (`te(z,x)` after
  `tero`). Next: `select=TRUE` with te.
- Widening, `te` on cr, fourth step (2026-11-20): `select=TRUE`. smoothCon's `null.space.penalty` `need.full` branch
  appends `U U'` over the null space of the summed te penalties (rank 3); `null_space_penalty` gives it at 1.6e-14
  (section 26d, `tests/test_te_basis.py`) with no engine change, and the refusal is dropped. REML gam eta 3.3e-5, se
  2.7e-3; discrete bam eta 3.6e-13, se 4.7e-13; three sp, structure, rank and names exact (`tests/test_te_fit.py`).
  `te` on cr is done (a te beside another smooth of its covariates stays refused: `gam.side`). Next: `t2`.
- Widening, `t2` on cr, first step (2026-11-20): the basis. `hgam.engine.gam_basis_t2` ports
  `smooth.construct.t2.smooth.spec`, `t2.model.matrix` (`full = FALSE`, no `ord`), `Predict.matrix.t2.smooth`, and
  smoothCon's scaling, sparse fit-constraint branch and `Cp` prediction constraint; `nat_param` gains type 3. Section
  27, `tests/test_t2_basis.py`: structure exact; margin P, raw X, C and Cp at 1.8e-14 up to column signs; X/S, Xp/Sp
  and PredictMat at 3.7e-14 up to an orthogonal map. `gam()` still refuses t2. Next: the REML fit.
- Widening, `t2` on cr, second step (2026-11-20): the REML fit. `t2(x, z, k=)` is parsed (`TensorCall(kind="t2")`) and
  built as `TermSpec(basis="t2")` in smoothCon's fit parameterisation; `G$P` is not ported (predictions agree:
  `[1, X]` and `[1, Xp]` span the same space, 1.1e-14), and `vcov`, `summary`, `k_check` refuse t2. Section 27b,
  `tests/test_t2_fit.py`: eta 2.4e-4 and 4.4e-4 (the second against mgcv's tight refit, PR #12 rule), se 3.1e-3,
  edf 3.5e-2 of the gate, predict 5.7e-4; fit at mgcv's sp 8.7e-12; structure exact. Next: discrete bam.
- Widening, `t2` on cr, third step (2026-11-20): discrete bam. `bam` calls `gam.setup(..., modCon = 2)`, so t2's fit
  constraint is `Cp` (dense, smoothCon's full QR branch; no `G$P`); `discrete.mf` compresses t2's covariates jointly
  (`uniquecombs`' text order ported with R's `as.character`, `r_double_string`) and the term is built on `mf0`
  (`t2_basis(frame=, mod_con=2)`). Section 27c, `tests/test_t2_discrete.py`: eta at most 6.3e-12, se 2.8e-11, predict
  5.6e-12, edf 4.8e-5 of the gate, |Cp| 5.9e-15, joint compress.df rows and index exact; structure exact. Next: `select=TRUE` with t2.
- Widening, `t2` on cr, fourth step (2026-11-21): `select=TRUE`. smoothCon's `null.space.penalty` (`need.full`, rank 3)
  is what `null_space_penalty` builds, at modCon 0 and 2 (section 27d1, 2.3e-14). Ported for discrete bam (27d4, 27d5:
  eta 1.4e-11, se 3.5e-11, edf 2.4e-5 of the gate, predict 7.2e-12). Still refused in a REML gam: on 27d3 the
  null-space sp's flat ridge leaves hgam's Newton search 1.3e-3 from mgcv's tight refit on prediction. Jonathan chose
  option (a) on PR #48. Next: follow-up (c), then (b) (step 3 above), then the bases (`tp` first).
- PR #48 follow-up (c) (2026-11-21): `control={"newton": {"conv.tol": ...}}` on `gam(method="REML")` (mgcv's
  `gam.control`, mgcv.r; default 1e-6 unchanged), through `fit_engine_gam(conv_tol=)` to the Newton search; every other
  `gam.control` entry and the option on discrete bam are refused. `tests/test_newton_conv_tol.py`: at 1e-12 against
  mgcv's tight refits, 27b2 eta 4.8e-10, predict 7.7e-10, se 2.6e-3; 27d3 (refusal bypassed in the test only) eta
  1.2e-9, predict 1.9e-9, se 2.5e-3, edf 1.4e-7 of the gate. Next: follow-up (b), the `newton` port.
- `tp`, one covariate (2026-11-22, measured, not ported): section 28 (`tests/test_tp_fit.py`). The moved
  `tp_basis` meets smoothCon's tp basis up to its gauge (design 6.2e-14, penalty 3.0e-14 in mgcv's basis); `s(x)` +
  cr, two tp smooths with an offset (Poisson) and `select=TRUE` meet every gate (eta at most 8.2e-12 on data and new
  data, se 3.2e-4 relative, edf 7.9e-9 of the gate). Still refused: the `max.knots` subsampling regime (more than 2000 rows and 2000 distinct values), tp in discrete bam, `by=` on tp, tp as the `fs`
  base, two-covariate tp. Next: `fs` on its default tp base.
- `fs` on its default tp base (2026-11-22, PR #55, open question): `tp_construct` (tp before smoothCon's
  `scale.penalty`) and `fs_basis(base="tp")` are in the engine, held to section 29a up to the null pair's rotation
  (range columns 2.5e-14; null pair as a subspace 4.5e-15). Fits stay refused: the null pair's rotation is set by
  rounding and moves an mgcv fs fit by about 1e-3 per 0.1 rad, and on the tp base the pinned image disagreed with
  mgcv 1.9.1 (eta 2.2e-3 and 3.0e-2 against hgam). Jonathan chose option (a) on PR #55 (2026-11-28): fits on a tp base stay refused; write `xt="cr"`.
