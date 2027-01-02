# Development session log

## 2027-01-02 (hundred-and-thirty-ninth slice): the coordinates bgam.fitd fits in

Jonathan, 2027-01-02: "Fix small-data bam next", the lost directions that the slice below found. Ported from
fast-REML.r (mgcv 1.9-4; 1.9-1 does the same there): `Sl.setup`'s reparameterization and `Sl.initial.repara`
(`InitialRepara`), `ldetSblock`, and `Sl.rSb`, whose sum of squares cannot make a step's penalty negative. The edf per
term is now always the fit's own diag(F), as `summary.gam` has it, so the slice below's `_identified` and the second
solve go. Held to mgcv on few rows with straight-line effects (section 82). Against mgcv on 500 made-up fits of 50 to
2,000 rows: 29 missed a gate before and none does now, leaving out one on which mgcv does not converge. On 332 of
finding 0007's designs: of the fits on which both converge 22 missed a gate before, none of 290 does now. Exit
benchmark at 10^6: eta 1.8e-8 from main, no slower, peak memory the same. Production formula at 10^5: eta 2.5e-6. PR
#155's review found that the ranks were still counted from eigenvalues above 1e-10, which drops genuine ones where
supplied knots are far apart. Each basis now states its rank (`_stated_rank`, `ModelDesign.penalty_ranks`), and
overlapping penalties are counted at mgcv's `eps^.8` on their plain sum (section 82b). On 75 such fits without
`select` all 75 missed a gate on main, 8 do now, by about mgcv's own rounding there. Tests: 1642 -> 1653 passed, 9
skipped, under the Sandybridge, Haswell and SkylakeX kernels. Under Nehalem the same unrelated test fails as on main.

## 2027-01-02 (hundred-and-thirty-eighth slice): a discrete bam with a singular X'WX + S

Jonathan, 2027-01-01: "Fix the bam error", the `LinAlgError` that PR #153's review met under OpenBLAS's Sandybridge kernel.
`fit_engine_bam` solved with X'WX + S again for the edf per term. That system is singular on every machine when a factor
level has weight 0 throughout, and to rounding when the smoothing parameters fall to 1e-16 on fewer rows than coefficients.
It now reads the fit's own diag(F) there, as `summary.gam` does (section 81, mgcv to rounding). The first version did so only
when the second solve failed. PR #154's review showed that with weight 0 on the reference level it does not fail and returns
noise, so the rule is now `_identified`: do the data and the penalties determine every coefficient, whatever the smoothing
parameters? 332 of finding 0007's designs as a discrete bam: 331 the same bit for bit, and one (6 rows, not converged) in its edf per
term only, which had been above its total. Found on the way and not
fixed: without `Sl.initial.repara` a bam on up to about 200 rows can lose a direction quietly (DEFERRED). Tests: 1632 -> 1642
passed, 9 skipped, under the Sandybridge, Haswell and SkylakeX kernels. Under Nehalem one unrelated test of exact equality
fails, as on main.

## 2027-01-01 (hundred-and-thirty-seventh slice): release 0.6.2

Jonathan, 2027-01-01: "Yes, prepare 0.6.2". `__version__ = "0.6.2"` and `## 0.6.2` in the CHANGELOG: PRs #151 and #152, and
the standard errors outside their 1% gate that the merge of #151 accepted. No engine change. DEFERRED and finding 0007 no
longer call one OpenBLAS kernel GitHub's, and DEFERRED has the measurements of a looser inner convergence test that was not
adopted. Tests: 1632 passed, 9 skipped, as on main. Jonathan merges and tags `v0.6.2`.

## 2027-01-01 (hundred-and-thirty-sixth slice): five small fits that 0.6.1 had lost

Jonathan, 2027-01-01: "Recover all five". Where the REML search ends at its lower bound, `_second_search` runs it once more
in 0.6.0's domain and keeps a minimum inside it. Held to mgcv started at sp = 100 (section 80): eta at most
5.4e-6, se 6.4e-6 relative. On finding 0007's 9276 designs 10 fits come back, 487 stay refused, and the 8570 fits that
worked are unchanged to the last bit, warnings included. Tests: 1623 -> 1632 passed, 9 skipped.
CI and the review of `7fcedce` showed that the 16-row fit was still refused under OpenBLAS's Haswell kernel: the second
search had to end in "full convergence", and rounding ends it in a step failure there. Such a stop is now accepted with
mgcv's warning. Lesson: run a fit this close to rounding with `OPENBLAS_CORETYPE=Haswell` too before pushing.

## 2027-01-01 (hundred-and-thirty-fifth slice): a warning for very small grids

Jonathan, 2027-01-01 (on a call): "Okay, so let's get on that", on a warning for tiny sparse grids and 0.6.1's changelog
line. Measured first, on 9276 made-up designs whose true curve is known (finding 0007): about 1 quiet fit in 100 leaves
nothing to estimate the scale from. `gam` and `bam` now give `HgamInterpolationWarning` below 1.25 residual degrees of
freedom; no number changes. Fixture: section 79. Two other findings are in DEFERRED. Tests: 1609 -> 1623 passed, 9
skipped.

## 2027-01-01 (hundred-and-thirty-fourth slice): release 0.6.1

Jonathan, 2027-01-01: "Merged, prepare 0.6.1". `__version__ = "0.6.1"` and `## 0.6.1` in the CHANGELOG: PR #149's two
fixes, and the few Gamma log fits outside eta's 1e-3, which the merge of #149 accepted. No engine change. Tests: 1609
passed, 9 skipped, as on main. Jonathan merges and tags `v0.6.1`.

## 2027-01-01 (hundred-and-thirty-third slice): REML gams that stopped with an error

Jonathan, 2027-01-01: "see if you can identify and rectify the sparse data issue". Two causes. P-IRLS overflowed from
`coef = 0`: `gam.fit3`'s main loop is ported (`_gam_fit3_recursion`) and runs where the plain one fails. The search
refused log10(lambda) at -2: the Newton domain now ends at -8. The draws behind DEFERRED's "47 of 200" were not kept;
rebuilt from section 77c's recipe in two readings, 51 and 57 of 200 stopped, and all 400 now fit (eta at most 9.5e-6).
Fixtures: section 78. Tests: 1584 passed, 9 skipped -> 1609 passed, 9 skipped.

## 2026-12-31 (hundred-and-thirty-second slice): PLAN 0.6 slice 6, release 0.6.0

`__version__ = "0.6.0"`, `## 0.6.0` in the CHANGELOG, and the README's figures against mgcv. No engine change. The final
ladder ran on `10f6116` (PR #147's first commit, the same engine), every gate met: one thread 0.68, 0.75 and 1.23 of
mgcv's time at 10^5, 10^6 and 10^7, whole years 0.16 at 10^7, 6571 MB at 3 x 10^7, and on four threads 0.73 and 0.66 at
10^6 and 10^7. Jonathan merges and tags `v0.6.0`.

## 2026-12-31 (hundred-and-thirty-first slice): PLAN 0.6 slice 5, X beta in blocks of rows

After slice 3 X beta took 153 s of a profiled 849 s fit at 10^7 (18%, one thread, default path), above PLAN's 10%.
`tensor_xb` was `tensorXb` step for step but made n-row temporaries for each product; it now forms 8192 rows at a time
from marginals stored by column. The tensor terms take about a third of the time, X beta as a whole a little
under half (PR #147's review), and eta is the same bit for bit (finding 0003, "X beta in blocks of rows").

## 2026-12-31 (hundred-and-thirtieth slice): PLAN 0.6 slice 4, `nthreads` in the benchmark

`pairs.py --nthreads k` and `bench`'s `nthreads` input set `bam`'s `nthreads` on both sides, with BLAS on one thread on
both (PLAN had four there; mgcv's help for `bam` advises against it). `pairs.py` also takes `--kernel-all-rows`. Tier 1
(mgcv 1.9-1, R's reference BLAS), one pair each on four threads, `[fast]` and every row compiled, with slice 5's change:
24.6 s against mgcv's 33.8 s at 10^6 (0.73) and 267 s against 393 s at 10^7 (0.68). Every key-result gate met.
Tier 3 without slice 5's change, 10^6 rows (run 53019484032, Xeon 6975P-C): 0.78 in all three pairs, 26.5 s against
34.0 s. PRIORITIES has the four-thread gate (Jonathan, 2026-12-31: "Add the limit"), and `compare.py` applies it.

## 2026-12-31 (hundred-and-twenty-ninth slice): PLAN 0.6 slice 3, threads

`hgam.bam(nthreads=k)` runs X'WX and X'Wz on k threads of hgam's own (`hgam.engine.parallel`): `XWXd`'s term pairs,
costliest first, with the compiled loops, and the blocks of rows without them. `predict(..., n_threads=k)` does the
same for `diag_xvx`. BLAS stays on one thread at every `nthreads`; until now `nthreads=k` meant k BLAS threads. Every
number is one thread's bit for bit (`tests/test_nthreads.py`). At 10^6, four threads take 59% of one thread's time on
the default install and 46% with `[fast]` and `kernel_all_rows=True` (finding 0004, "As built"). The first review found
that a model the compact design refuses (`tp`) left the pool unused; its blocks of rows now run on it. Jonathan chose
threads for both installs (2026-12-31).

## 2026-12-31 (hundred-and-twenty-eighth slice): PLAN 0.6 slice 2, the fit's memory at 3 x 10^7

The default fit on the synthetic frame at 3 x 10^7 peaks at 6538 MB (tier 1), against 7807 MB for 0.2.0 at tier 3 and
PLAN's 7000 MB. Index columns and factor codes stay int32, columns are float64 only while they are compressed, and the
P-IRLS loop drops each full-length vector before the next (finding 0003, "fifth step"). Every number is main's bit for
bit at 60,000 rows on both frames, reduction on and off. The traced peak grows by 143 bytes a row (191 on main), held
at 155 by `tests/test_fit_memory.py`. Tests: 1573 -> 1574 passed, 7 skipped, without Numba. Also here: the
0.2 ladder's first rows under the one-machine `bench`, and `compare.py` says so when a later pair lacks a set-up (the
review of PR #143). The dev session now starts the `bench` runs itself (Jonathan, 2026-12-31).

## 2026-12-31 (hundred-and-twenty-seventh slice): PLAN 0.6 slice 1, both sides timed on one machine

Jonathan, 2026-12-30: "Start hgam 0.6". `benchmarks/pairs.py` runs mgcv and hgam in turn, three pairs, a process
each; `compare.py` takes the pairs and gates time on the median of their ratios (finding 0005, section 1), key results
on every pair, and equal processor, cores and thread settings, which both records now carry with the BLAS. `bench.yml`
is one job: `pairs.py`, with mgcv through `docker run` on the pinned image, and hgam alone from 3 x 10^7. No change to
`src/`. Tier 1, 10^5 rows, one thread: ratios 0.90, 1.00 and 0.91, eta 1.6e-6. Tests: 1570 + 7 skipped -> 1573 + 7
skipped without Numba. PRIORITIES now describes this method (Jonathan, 2026-12-31: "Update the wording"). Left for
Jonathan: the ladder under the new `bench`.

## 2026-12-28 (hundred-and-twenty-sixth slice): release 0.5.1, and the size of the `cs` order dependence

Jonathan, 2026-12-28: "Look into the cs fits" (four that the second review of PR #141 found outside the eta gate on
sparse designs), then the go for 0.5.1. The cause is the one section 33 records: rounding decides which null vector of a
`cs` penalty gets the larger shrinkage. 21 made-up sparse fits agree with mgcv to 9.2e-5 on eta once the order is the
same. The size in DEFERRED (about 2e-3) was too low: on age by duration cells the swap moves mgcv's own eta by up to
7.8e-2 at 10,000 to 18,000 deaths. hgam and mgcv pick different orders on 69 of 195 integer grids, and on 98 with
mgcv's own knots, so there is no port that settles it. DEFERRED corrected, `ts` recommended in the README.
`__version__ = "0.5.1"`, `## 0.5.1` in the CHANGELOG, one test for `gam_side`'s t2 refusal (the review's nit). No
engine change. Tests: 1575 + 1 skipped -> 1576 + 1 skipped with Numba. Jonathan merges and tags `v0.5.1`. Next: PLAN
0.6.

## 2026-12-28 (hundred-and-twenty-fifth slice): the start of a rank-deficient REML gam, and `gam.side`

Two reports from Polaris-re's ILEC trial (Jonathan, 2026-12-28: "Fix both"). (1) The search of a REML gam with a
redundant coefficient stopped early: `initial.spg` was given the pivoted design where `estimate.gam` gives it all of
`G$X`, and one column can move every start by a decade. Now the whole design. Section 77a (tier 1, mgcv 1.9.1): the
start 4e-15, eta 8.0e-9 (0.49 and 9.3e-3 before). (2) `ti()` columns "kept where mgcv drops them" was mgcv 1.9-1's
`gam.side`, whose `with.pen` default changed in 1.9-2; hgam already matched 1.9-4 on such a grid (section 77b, eta
3.5e-10). The review of PR #141 then showed the other side of it: where 1.9-4 does delete a `ti` column, the start
from the whole design counts a column mgcv has already deleted (7 of 151 sparse grids outside the eta gate, 1 on
main). So `gam.side` is ported, `hgam.engine.gam_side`, with `with.pen = TRUE` (ADR 0006, section 77c, three designs:
start 1e-14, eta 3.1e-8). Over the review's 200 draws: 153 fit, every start and deleted column mgcv's, eta at most
8.4e-5; the other 47 raise an error on main too (DEFERRED). The port takes 0.27 s of a 19 s fit at 40,665 rows by 103
columns. Tests: 1569 + 1 skipped -> 1575 + 1 skipped with Numba. PR #141, branch `dev/2026-12-28-gam-side`. Next:
PLAN 0.6.

## 2026-12-26 (hundred-and-twenty-fourth slice): release 0.5.0

PLAN 0.5, item 3: `__version__ = "0.5.0"`, `## 0.5.0` in the CHANGELOG. No code change. Jonathan merges and tags
`v0.5.0`; `release.yml` publishes. Branch `dev/2026-12-26-release-0.5.0`, PR #140. Its review found that the
changelog gave the old `Vc` error's size on section 75a's designs only (1.3% of `Vc - Vp`, 0.12% on a standard error).
Over the 78 fits `tests/test_gam_vc.py` holds, 0.4.0 against 0.5.0, it is 3.0% and 0.36%
(`gam_binomial_cloglog_te_reml`); the changelog now says so. Next: PLAN 0.6 (threads, fair benchmark).

## 2026-12-26 (hundred-and-twenty-third slice): Vc for a discrete bam

PLAN 0.5, item 2: `bgam.fitd`'s "sp uncertainty correction" (bam.r) from the last `Sl.fitChol`'s `db` and Hessian, in
place of the refusal; `vcov(unconditional=True)` and `predict(se_fit=True, unconditional=True)`, t2 and rank-deficient
discrete fits included in `predict`. Tier 1 (mgcv 1.9.1), relative: at mgcv's own last update Hessian 1.2e-13, d(beta)/
d(rho) 3.3e-11, `Vc - Vp` 9.9e-10 (76c); unconditional se on 92 fits 5.6e-7 (76a, 76b); the exit fit's `Vc` diagonal
1.9e-5 (section 20). mgcv's `predict` on a bam ignores `unconditional`; hgam's does not (DEFERRED). Tests: 1468 + 7
skipped -> 1563 + 7 skipped. Branch `dev/2026-12-26-bam-discrete-vc`. Next: release 0.5.0.

## 2026-12-26 (hundred-and-twenty-second slice): Vc, the REML Hessian and d(eta)/d(rho) held to mgcv

PLAN 0.5, item 1 (Jonathan, 2026-12-26): sections 75a to 75d, the comparisons Polaris-re held on its copy of the
engine, on the same designs and seeds plus every REML gam fixture. They found two errors, both fixed: `Vc` included
dw/d(rho), which `Vb.corr` leaves out, and with a free scale ridged the profiled Hessian instead of the joint one (up
to 1.3% of `Vc - Vp`); Appendix B's derivatives of log|S|+ dropped the cross block `get_stableS` keeps (two `sz`
`select=TRUE` fits: eta 6.6e-5 and 3.0e-5 -> 6.5e-11 and 3.2e-11). Tier 1 (mgcv 1.9.1), relative: known scale, Hessian
1.1e-9, d(eta)/d(rho) 1.2e-10, `Vc - Vp` 3.5e-10; free scale 9.7e-9, 3.7e-10, 2.7e-9; log|S|+ and its derivatives
3.2e-9. `fs` REML fits now refuse `Vc` (DEFERRED). Tests: 1359 + 7 skipped -> 1468 + 7 skipped. Branch
`dev/2026-12-26-gam-vc-mgcv`. Next: `Vc` for discrete bam.

## 2026-12-24 (hundred-and-twenty-first slice): a constant offset in a discrete bam

Polaris-re's swap to hgam found that a discrete `bam` refused an offset (or any numeric column) with one distinct
value. `discrete.mf` pads it with `sample(x, size, replace = TRUE)`, which for one value `v >= 1` draws from
`1:floor(v)` and otherwise repeats `v`; `_sample_pad` ports both branches with the same draws. After the PR #137
review the port is used for the offset and the prior weights only: a constant numeric `by` (c = 5) passed the
padding but missed mgcv's se by 3.6%, so any other one-valued numeric column is still refused. Section 74f records
`sample()`'s draws and the next `runif` for v in 0.4, 1, 1.609, 3, 5, 5.7.
Section 74 (`bam_discrete_constant_offset`): offsets `log(2)` and `log(5)`, `log(5)` with weights 3 on every row, and
`log(5)` as `offset=`; eta to 9e-14, null deviance to 3e-15 (tier 1, mgcv 1.9.1). Tests: 1344 + 7 skipped → 1359 + 7
skipped. Branch `dev/2026-12-24-constant-offset`, PR #137, for 0.4.0 before the tag. The second review: a column that is
the offset or the weights and also a term's variable is refused too (mgcv keeps one more coefficient).

## 2026-12-23 (hundred-and-twentieth slice): the next release is 0.4.0

Jonathan decided that the 0.3.0 follow-ups (PR #134, #135, both merged) ship as 0.4.0, not 0.3.1: they add API
(`hgam.bam(allow_unverified_select=)`, `summary().r_sq`, `summary().null_deviance_with_offset`) and change results
(bam's null deviance, the narrowed `select=True` allowlist), and the CHANGELOG follows semantic versioning. The
threads and fair benchmark milestone moves from 0.4 to 0.5 in PLAN. Comments and docstrings that said PLAN 0.3.1
now say 0.4.0; dated history keeps 0.3.1. The same PR prepares the release: `__version__ = "0.4.0"`, `## 0.4.0` in
the CHANGELOG. Jonathan merges and tags `v0.4.0`. Next: PLAN 0.5 (threads and a fair benchmark).

## 2026-12-21 (hundred-and-nineteenth slice): 0.3.1, second item (null deviance per path)

`null_deviance(..., discrete=)` follows mgcv 1.9-4 per path: bam's weighted mean of `y` without the offset
(bam.r), gam's intercept refit with the offset (mgcv.r); the offset-aware null is `null_deviance_with_offset`.
`summary().r_sq` ports `summary.gam`'s `r.sq`. Section 73 (`null_deviance_paths`): bam with a formula offset, an
`offset=` argument and none, REML gam with and without an offset; null deviances at 2e-16 rel, dev.expl 6.5e-9,
r.sq 8.6e-11 (tier 1, mgcv 1.9.1). The benchmarks record deviance, null deviance, dev.expl and r.sq on both sides
and `compare.py` reports them (not gated). Tests: 1337 + 7 skipped → 1344 + 7 skipped. Branch
`dev/2026-12-21-null-deviance`. Next: release 0.3.1, then 0.4 (renamed 0.4.0 and 0.5 on 2026-12-23).

## 2026-12-21 (hundred-and-eighteenth slice): 0.3.1, first item (select=True over a grid of k and knots)

Jonathan widened the item on 2026-12-21 (his 0.3.1 scope request, items 3 and 5). Section 70c
(`select_factor_by_grid_quasipoisson`, `select_factor_by_grid_quasibinomial`, replacing a first k = 9 / 11 version):
section 70's 20 windows, ordered and unordered `by`, k 5 to 20, knots default / even / uneven / quantile,
quasipoisson/log and quasibinomial/logit, plus four quasipoisson mixes of 9 and 11; 5,250 of 5,280 draws meet every
gate (tier 1, mgcv 1.9.1). The 30 misses: quasibinomial, uneven knots, k 13 to 20, four windows; mgcv's own fit
degenerates in half. Revised 2026-12-22 on the PR #134 review (denser knots `seq(0, 1)^3` miss for quasibinomial at
k 8, 10, 12; an estimated quasipoisson scale with supplied knots misses at k 16): quasipoisson gains denser knots and
an estimated-scale setting with default knots. Full run: quasipoisson supplied knots miss 2 of 2,560 (denser, k 7
and 12), quasipoisson estimated scale misses 1 of 640 (k 12); default knots at a fixed scale (800 with the mixes)
and quasibinomial default knots (640) all pass. Allowlist: one k from 5 to 20 per covariate (or the 9 / 11 mixes),
default knots, quasipoisson/log at a fixed scale or quasibinomial/logit; supplied knots refused, so production
still needs the switch. `hgam.bam` takes `allow_unverified_select`. ADR 0005 amendment 1. Section 70 reproduces byte for byte. Default test fits the first and
last draw at k 5, 9, 10, 11, 12, 14, 20; `HGAM_ALL_DRAWS=1` gates every one of the 1,440 accepted draws
(all pass). Tests: 1325 + 7 skipped → 1337 + 7 skipped. PR #134, merged 2026-12-23. Branch `dev/2026-12-22-select-grid`.
Item 4 (rank-deficient supplied knots with `re` terms) not reproduced: four synthetic frames with the model matrix
rank-deficient by up to 41 columns, five knots inside one gap between whole ages, both `re` terms, scale 1.6; hgam
matches mgcv's deviance to 1e-6 in each. Jonathan's original Dec 20 script does not reproduce either (with and without numba); he closed the item on 2026-12-22 since hgam matches mgcv. Next: 0.3.1 second item (null deviance), its own PR.

## 2026-12-16 (hundred-and-seventeenth slice): the 0.3.0 final release

#131 merged, `v0.3.0rc1` tagged. Jonathan's first rc1 report on production data: the full formula fits; eta max 6.6 in sparse levels of the random effect terms (withdrawn 2026-12-17, below).
Tests: 1325 + 7 skipped → 1325 + 7 skipped (version and docs only). `make lint` clean. No fixture changed.
`__version__ = "0.3.0"`, changelog `## 0.3.0` with the validation and the `k != 10` select limitation; PLAN 0.3 done. Jonathan merges and tags `v0.3.0`. Next: 0.3.1, section 70's draws at k = 9 and 11.
Review of `dc0e58b` (Needs discussion): the CHANGELOG lead now names the `k` section 70 measured; Jonathan chose option (a) on #132, so finding 0006 states the cause as a hypothesis with the select path not ruled out.
2026-12-17: Jonathan's second report replaces the first: on mgcv's exact frame (8,934,511 rows) eta 2.1e-8, coefficients 3.4e-8, edf / log10(sp) to 4 d.p., 1.50x; the 6.6 came from his re-aggregated frame and is withdrawn. Second known limitation: `bam`'s null deviance (mgcv ignores the offset, `bam.r:2790`, checked). Next: 0.3.1, two PRs.

## 2026-12-13 (hundred-and-sixteenth slice): PLAN 0.3 slice 9, ninth step (the 0.3.0 release)

No open PR at the start (#130 merged). Jonathan's `bench` dispatch with `frame: production` at `cc7f09e` (tier 3): 10^6 1.77x, 1114 MB; 9 x 10^6 395 / 367 s = 1.08x, 5720 MB; eta 1.0e-8, se 5.2e-8, Chi.sq 8.5e-7, `re` rows gated; all gates met (finding 0006).
Tests: 1325 + 7 skipped → 1325 + 7 skipped (version and docs only). `make lint` clean. No fixture changed.
0.3.0 changelog entry and `__version__`; then, on Jonathan's decision on #131, `0.3.0rc1`, `release.yml`'s `--prerelease`, PLAN items 4-5 amended. Waits for Jonathan: merge, tag `v0.3.0rc1`, `validate_gammi.py` on rc1. Next: the 0.3.0 final release.

## 2026-12-12 (hundred-and-fifteenth slice): PLAN 0.3 slice 9, eighth step (the production frame in `bench.yml`)

No open PR at the start. `bench.yml` gains `frame: production` (runs `production_frame.R` / `.py`; `compare.py` unchanged gates the `re` rows in the pinned R); conflicting inputs fail the job. Changes `.github/`, so it waits for Jonathan's merge.
Tests: 1325 + 7 skipped → 1325 + 7 skipped (workflow and docs only). `make lint` clean. No fixture changed.
The chain locally at 10^5, tier 1 (mgcv 1.9.1, R 4.3.3): 0.68x, eta 5.2e-6, all gates met, exit 0. Next: Jonathan dispatches 10^6 and 9 x 10^6; then the 0.3.0 release.

## 2026-12-12 (hundred-and-fourteenth slice, same run): PLAN 0.3 slice 9, seventh step (the smooth-term rows at full size)

#128 merged first (auto_merge, six conditions listed on the PR); the proxy refused deleting its branch. The production benchmark records carry `summary()`'s smooth-term rows, and `compare.py` gates them (`summary_rows`). #128's nits done.
Tests: 1324 + 7 skipped → 1325 + 7 skipped (+1 `test_compare_summary_rows`). `make lint` clean. No fixture changed.
Tier 1, one thread, both sides: 10^6 1.14x, 9 x 10^6 0.86x (641 / 746 s), 5559 MB; Ref.df exact, non-`re` Chi.sq 8.8e-7; `re` rows reported only (R 4.3.3 keeps chol's trailing rows). Next: the production frame in `bench.yml`, to gate the `re` rows in the pinned image.

## 2026-12-12 (hundred-and-thirteenth slice): PLAN 0.3 slice 9, sixth step (the `re` by block in the indexed accumulation, PR #128)

Overlap: this run took the same next slice as #127 (opened and merged between this run's PR list and its push); #128 was merged onto it. Profile of main at 9 x 10^6: the indexed cross products were 75% of the fit, 100 of their 182 gathered columns the `re` by block. That block is now indexed, its by value folded into the weights.
Tests: 1319 + 7 skipped (main after #127) → 1324 + 7 skipped (+5 `tests/test_re_numeric_by.py`; two label assertions now list the by block). `make lint` clean.
Tier 1, one thread, merged head `6529d40`: 10^6 87.8 s, 1.47x; 9 x 10^6 620.6 s, 1.50x against the fastest mgcv run (413.7 s), 5548 MB, eta 1.0e-8; every gate met (finding 0006). Nothing deferred.

## 2026-12-12 (hundred-and-twelfth slice): PLAN 0.3 slice 9, fifth step (the indexed X'WX's scatter)

No open PR at the start. Profile at 10^6: 106 of 161 s in `_indexed_cross_products`, 31 s of it SciPy's per-chunk sparse scatter (a `ravel` copy and a COO sort each time). The weighted rows are now written once in C order and scattered through a CSC on the index; X'WX / X'Wz bit-identical; one call 3.7 to 3.1 s.
Tests: 1315 + 7 skipped → 1319 + 7 skipped (+4: `test_indexed_products_are_the_dense_rows_products` also at an `intp` index). `make lint` clean. No fixture changed.
Ladder, tier 1, one thread: 10^6 120.4 / 76.9 s = 1.57; 9 x 10^6 1022.3 / 494.7 s = 2.07, 5570 MB, eta 1.0e-8, se 5.3e-8, edf 2.6e-5 of gate; all gates met. mgcv was 20% slower than in the fourth step's run; against those times 2.47 (finding 0006).

## 2026-12-12 (hundred-and-eleventh slice, same run): PLAN 0.3 slice 9, fourth step (the ladder)

PR #125 merged first (auto_merge, six conditions listed on the PR); the proxy refused deleting its branch. `compare.py` gains the production frame's gates; PR #125's nit (assert a tier-3 fixture zeroes `chol`'s rows) done.
Tests: 1315 + 7 skipped → 1315 + 7 skipped (the compare test gains production cases; the nit is an assertion). `make lint` clean.
Tier 1, one thread: 10^6 2.08x mgcv, 817 MB, eta 3.7e-12, all gates; 9 x 10^6 **2.62x (miss)**, 5597 MB (gate met), eta 1.0e-8, se 5.3e-8, edf 2.6e-5 of gate (finding 0006). Next: profile the 9 x 10^6 fit.

## 2026-12-12 (hundred-and-tenth slice): PLAN 0.3 slice 9, third step (the production `summary` rows, PR #125)

Ported `recov`'s `re` branch (mgcv.r) for `reTest`, and bam's `b$R` (`bam_r`; rows past the rank zero, as the pinned R 4.6.1's `chol(pivot = TRUE)` returns them; R 4.3.3 kept `dpstrf`'s unfactored rows, which made mgcv's own rows move with rounding, found when the first tier-3 run failed). 58b records `summary`'s tables; new section 72 (`re_test_recov`); every other fixture byte-identical.
Tests: 1309 + 7 skipped → 1315 + 7 skipped (+5 `tests/test_re_test_recov.py`, +1 `test_the_production_summary_against_mgcv`; `test_summary`'s "left out beside a random effect" now asserts the rows are reported). `make lint` clean.
Tier 3 (mgcv 1.9.4): every summary row at its gate; 58b at 10^5 Chi.sq 1.1e-3 rel, p 1.05e-6 of gate, p.table 6.1e-7; 72b Chi.sq 1.6e-12, p 1.05e-10 of gate; 72a 7.0e-12 / 4.0e-11. Nothing deferred.

## 2026-12-12 (hundred-and-ninth slice, same run): PLAN 0.3 slice 9, second step (the production fit at 10^5)

PR #123 merged first (auto_merge, six conditions listed on the PR); the proxy refused deleting its branch. No source change: `tests/test_production_fit.py` holds `benchmarks/production_frame.fit` at 10^5 to section 58b; no fixture changed.
Tests: 1307 + 7 skipped → 1309 + 7 skipped (+2). `make lint` clean.
Tier 1, mgcv 1.9.1: structure exact (1282 coefficients, 19 sp), eta 3.4e-6, se 4.3e-6 rel, edf 2.4e-5 of gate. Fit about 31 to 38 s, one thread.
Not yet held: the `summary` smooth-term rows (need `recov`'s `re` branch); that is the next step.

## 2026-12-12 (hundred-and-eighth slice): PLAN 0.3 slice 9, first step (a factor `by` on `cr` in the compact design)

`compact_design` / `predict_compact_design` port bam.r's factor-by block: the level dummy `by.var == by.level`, then the constrained `cr` basis (`dt` 2). New fixture section 71 (`factor_by_discrete`, ordered and unordered by); every other fixture regenerated byte-identical.
Tests: 1300 + 7 skipped → 1307 + 7 skipped (+7 `tests/test_factor_by_discrete.py`; one refusal case in `test_discrete_design` moved from `cr` to `tp`). `make lint` clean.
Tier 1, mgcv 1.9.1: Xd / Xbd / X'WX ≤ 3.2e-15 rel; bam eta 3.8e-8, se 2.3e-11 rel, edf 2.5e-7 of gate; predict.bamd eta 4.6e-8, se 2.3e-11.
The production fit at 10^5 now runs on the compact design: 37.4 s, 387 MB, one thread (mgcv 38.7 s, 838 MB). Next: hold it to 58b.

## 2026-12-12 (hundred-and-seventh slice, same run): PLAN 0.3 slice 8 (`select=True` beside a factor `by`, gap 5)

ADR-258's refusal is lifted for `bam(discrete=True)` when a bare `cr` smooth sits beside one `cr` smooth of the same covariate with a two-level factor `by` (ordered or not). That path now runs the ported `bgam.fitd`. `gam(method="REML")`, more levels, a second `by` and `ti` stay refused. New fixture section 70 (`select_factor_by_draws`, 2 x 20 draws); every other fixture regenerated byte-identical. PR #121 merged first (auto_merge, six conditions listed on the PR); the proxy refused deleting its branch. The production formula now fits.
Tests: 1290 + 7 skipped → 1294 + 7 skipped (+5 `tests/test_select_factor_by_draws.py`, +1 `test_the_production_fit_runs`; −2 refusal-only: `test_production_frame`'s gap-5 case and `test_the_production_fit_is_refused_today`). `make lint` clean.
Tier 1, mgcv 1.9.1, 40 of 40 draws meet every gate. Ordered: eta 2.8e-9, se 2.0e-8 rel, edf 2.7e-4 of gate. Unordered: eta 2.3e-5, se 4.5e-9, edf 3.2e-3.
Review follow-up (`5d9d0e0`): the allowlist was narrowed to section 70's setting (no `cs`, `k = 10`, main effect present, quasipoisson), and the draws test now asserts n_sp. Tests 1294 → 1300.
Found: at 10^5 the production fit is refused by the dense-design guard, because a factor `by` on `cr` is not in the compact design. That is slice 9's first step.

## 2026-12-12 (hundred-and-sixth slice): PLAN 0.3 slice 7 (offset with prior weights, gap 7)

`discrete.mf` with an offset beside prior weights: formula `offset(x)` before `(weights)`, an `offset=` argument after it (`ModelSpec.offset_in_formula`); the refusal is gone. Found on the way and fixed: `predict.gam` / `predict.bamd` ignore an `offset=` argument, and hgam's predict added it. New fixture section 69 (`bam_discrete_offset_weights`); every other fixture regenerated byte-identical.
Tests: 1282 + 7 skipped → 1290 + 7 skipped (+10 `tests/test_offset_weights.py`; −2 refusal-only: `test_production_frame`'s "7 offset with prior weights" case and `test_discrete_constraint_rows::test_an_offset_beside_prior_weights_is_refused_in_a_discrete_fit`). `make lint` clean.
Tier 1, mgcv 1.9.1, both offset forms: bam eta 3.9e-14, se 1.7e-14 rel, edf 2.5e-6 of gate, p.table 6.6e-14 / 1.8e-14, predict.bamd 3.8e-14 / 1.7e-14; 69c gam with `offset=` predict eta 1.2e-10, se 4.0e-10 rel.
Nothing deferred. The production fit still stops at ADR-258's select + by refusal (slice 8).

## 2026-12-12 (hundred-and-fifth slice, same run): PLAN 0.3 slice 6, first step (fixed scale)

`hgam.bam(scale=phi)`: `bgam.fitd`'s `scale > 0` branch for quasipoisson/log (`phi.fixed`, `Vp = PP * scale`), `summary` with a known scale. New fixture section 68 (`bam_discrete_fixed_scale`); every other fixture regenerated byte-identical. PR #119 merged first (auto_merge, six conditions listed on the PR); the proxy refused deleting its branch.
Tests: 1274 + 7 skipped → 1279 + 7 skipped at the first push (+6 `tests/test_fixed_scale.py`; −1 refusal-only `test_hgam_refuses_a_fixed_scale` replaced by them). `make lint` clean.
Tier 1, mgcv 1.9.1: eta 4.4e-12, se 2.7e-11 rel, edf 3.5e-4 of gate, p.table 3.5e-13 / 5.4e-12, predict.bamd 4.5e-12 / 2.7e-11.
Review follow-up (`fb7c55c`): smooth tests (`reTest` at `b$sig2`) for a fixed quasi scale, section 68b: Chi.sq 3.9e-14 rel, Ref.df exact; tests 1279 → 1282. Deferred: `gam(scale=)` REML, other families' fixed scale. The production fit now stops at ADR-258's select + by refusal.

## 2026-12-12 (hundred-and-fourth slice): quasipoisson REML score in `newton`'s `score.scale` (option (c) on #118)

`mgcv_reml_score_offset` covers free-scale families (gam.fit3's scale-unknown `REML`, `fix.family.ls`): quasi `-n/2 log(2 pi) - sum(log w)/2`, gaussian `-sum(log w)/2`, Gamma 0; `score.scale` 103 on section 67 (was 9.3e3). New fixture section 67 (`ordered_by_quasipoisson_reml`); every other fixture regenerated byte-identical.
Tests: 1269 + 7 skipped → 1274 + 7 skipped (+5 `tests/test_quasi_reml_score.py`). `make lint` clean.
Tier 1, mgcv 1.9.1: section 67 eta 1.7e-5 (was 3.0e-3), se 6.6e-5 rel, edf 4.4e-3 of gate, predict alike; score + offset vs `gcv.ubre` 2.1e-5 (38a 1e-6 rel). 38a/38b/61b/63 unchanged.
Deferred: `log(scale)` as newton's extra coordinate (DEFERRED `score.scale` line rewritten, quasipoisson gap removed).

## 2026-12-12 (hundred-and-third slice, same run): PLAN 0.3 slice 5, second step (ordered factor `by`)

`Factor(..., ordered=True)` (ADR 0004); as a smooth's `by` no smooth for the first level (`smoothCon`), refused elsewhere by name. New fixture section 66 (`ordered_by`), only that section run locally. PR #117 merged first (auto_merge, six conditions listed on the PR); the proxy refused deleting its branch. Slice 5 done.
Tests: 1259 + 7 skipped → 1269 + 7 skipped (+11 `tests/test_ordered_by.py`; −1 refusal-only "6 ordered by" case replaced by them). `make lint` clean.
Tier 1, mgcv 1.9.1: poisson REML gam eta 7.7e-12, se 2.3e-11, edf 1.2e-9 of gate; discrete quasipoisson bam eta 2.0e-11, se 2.0e-11, edf 2.4e-7 of gate; predicts alike.
Deferred: a quasipoisson REML gam of the same formula misses (eta 3.0e-3) because hgam's quasipoisson `score.scale` is not mgcv's (DEFERRED; the gam fixture is poisson).

## 2026-12-12 (hundred-and-second slice): PLAN 0.3 slice 5, first step (`m` on `cr`)

`s(x, bs="cr", m=...)` accepted (numeric literal or `c()`), no effect, as mgcv's cr constructor never reads `p.order` (ADR 0003); refused elsewhere. New fixture section 65 (`cr_m`), only that section run locally (append-only change).
Tests: 1250 + 7 skipped → 1259 + 7 skipped (+10 `tests/test_cr_m.py`; −1 refusal-only "2 m on cr" case replaced by them; `test_formula`'s m refusal moved to `bs="tp"`). `make lint` clean.
Tier 1, mgcv 1.9.1: mgcv with vs without m 0 (coef, eta, sp); hgam with vs without m bit-identical; bam eta 4.6e-14, se 6.1e-14 rel, edf 4.0e-7 of gate. Nothing deferred.

## 2026-12-12 (hundred-and-first slice, same run): PLAN 0.3 slice 4, second step (numeric parametric terms in the compact design)

Numeric parametric column compressed with the parametric frame and laid out as one `terms2tensor` margin (`dt` 1, `qc` 0) in `compact_design` and `predict_compact_design`; `x + s(x)` in a discrete fit refused by name. New fixture section 64 (`numeric_parametric_discrete`). PR #115 merged first (auto_merge, six conditions listed on the PR). Slice 4 done.
Tests: 1248 + 7 skipped → 1250 + 7 skipped (+4 `tests/test_numeric_parametric.py`; −2 refusal-only cases replaced by the section 64 tests). `make lint` clean.
Tier 1, mgcv 1.9.1: Xd / Xbd / XWXd ≤ 1.8e-15 rel (gate 1e-8); bam eta 2.1e-8, se 4.7e-14, edf 1.2e-7 of gate; predict.bamd eta 2.1e-8, se 4.8e-14. Nothing deferred.

## 2026-12-12 (hundredth slice): PLAN 0.3 slice 4, first step (numeric parametric terms in `gam`)

A bare numeric column is `TermSpec(basis="numeric")`, one unpenalised column (`model.matrix`, gam.setup); parametric terms sorted by degree as R's `terms`. Refused by name: numeric in an interaction, bool column, no smooth term, discrete bam (step 2). New fixture section 63 (`numeric_parametric`), only that section run locally (the script change is append-only).
Tests: 1240 + 7 skipped → 1248 + 7 skipped (+8 `tests/test_numeric_parametric.py`; three refusal tests' messages changed: production frame gap 1, `y ~ x`, bool column). `make lint` clean.
Tier 1, mgcv 1.9.1: eta 3.2e-7 (gate 1e-3), se 1.2e-6 rel (1%), edf 1.3e-4 of gate, predict eta 3.2e-7 / se 1.2e-6, model matrix exact. Review follow-up: PLAN updated; term order held to new section 63b (names and X exact, eta 8.4e-12). Nothing deferred.

## 2026-12-11 (ninety-ninth slice, same run): PLAN 0.3 slice 3, second step (discrete `predict` with a numeric `by` on `re`)

`predict_compact_ported` / `_predict_smooth` take `re` with a numeric by (by column, then indicator, `dt` 2). New fixture section 62 (`re_numeric_by_predict`); every other fixture regenerated byte-identical. PR #113 merged first (auto_merge, six conditions listed on the PR).
Tests: 1239 + 7 skipped → 1240 + 7 skipped (+1 `tests/test_re_numeric_by.py`). `make lint` clean.
Tier 1, mgcv 1.9.1: eta 2.1e-13 (gate 1e-3), se 1.4e-13 relative (gate 1%). By term's cost at 10^5 / 10^6, one thread: +10.9 / +8.3 s fit, p x p work, not folded into the indexed path (finding 0006). Nothing deferred.

## 2026-12-11 (ninety-eighth slice): PLAN 0.3 slice 3, first step (numeric `by` on `re`)

`s(f, bs="re", by=z)`, numeric `z`: `smoothCon`'s numeric-by branch in `build_python_re_term` and the dense predict; in `compact_design` the by column then the indicator (`dt` 2, not indexed). Discrete predict keeps the dense route (next step). New fixture section 61 (`re_numeric_by`); every other fixture regenerated byte-identical.
Tests: 1235 + 7 skipped → 1239 + 7 skipped (+6 `tests/test_re_numeric_by.py`; −2 refusal-only cases it replaces). `make lint` clean.
Tier 1, mgcv 1.9.1: smoothCon X 0; gam eta 3.0e-7, se 5.3e-7 rel, edf 1.7e-4 of gate; gam predict eta 3.0e-7, se 5.3e-7; compact Xd/Xbd/XWXd ≤ 5.2e-15; bam eta 2.0e-13, se 1.4e-13. Nothing deferred.

## 2026-12-11 (ninety-seventh slice, same run): PLAN 0.3 slice 2, third step (`predict` with `re` on the compact design)

`predict_compact_ported` accepts a one-variable `re` without `by`; `predict_compact_design` builds its marginal (`PredictMat`'s `model.matrix(~ g - 1)` at newdata's levels) and marks it `indexed`. New fixture section 60 (`bam_discrete_two_re_predict`: `predict(b59, newdata, se.fit = TRUE)` on 2000 new rows); every other fixture regenerated byte-identical. PR #111's review nit carried: the indexed-path tests set `discrete_ops._KERNEL = None`.
Tests: 1232 + 7 skipped → 1235 + 7 skipped (+3 `tests/test_discrete_re.py`). `make lint` clean.
Tier 1, mgcv 1.9.1: eta 1.7e-13 (gate 1e-3), se 6.2e-13 relative (gate 1%); compact vs dense route 1e-12 / 1e-11. Predict at 10^5 rows: 2.8 s against the dense route's 157.1 s (finding 0006). Nothing deferred.

## 2026-12-11 (ninety-sixth slice): PLAN 0.3 slice 2, second step (indexed X'WX for `re`)

`CompactDesign.cross_products` accumulates every product with an `re` block by its index column (`XWXijs`'s single-marginal diagonal branch, discrete.c 1.9-4; COO for `re` x `re`; `M' S` for `re` x the rest) and gathers dense rows only for the other blocks (`CompactDesign.indexed`). The Numba kernel path is unchanged.
Tests: 1226 + 7 skipped → 1232 + 7 skipped (+6 `tests/test_discrete_re.py`: indexed vs chunked at 1e-12 with `drop`, blocks and distinct rows; the refusal of a bad `indexed`). `make lint` clean. Section 59's X'WX / X'Wz still at 1e-8 against `XWXd` / `XWyd`.
Two `re` terms (p = 1111), one thread, container: 70.4 → 13.5 to 15.4 s at 10^5, 119.5 → 18.9 to 22.7 s at 10^6 (mgcv on the runner 22.9 and 20.0 s); eta against the chunked fit 2.5e-14 and 4.5e-14 (finding 0006). Nothing deferred.

## 2026-12-11 (ninety-fifth slice, same run): PLAN 0.3 slice 2, first step (`re` in the compact design)

`compact_design` ports a one-variable `re` (bam.r's "not a tensor smooth" marginal, the level indicator, `qc` 0); section 59 holds the design, `Xbd`, `XWXd` and `XWyd` to mgcv at 1e-8 (structure exact) and the fit to its gates on the production frame at 10^4.
Tests: 1223 + 7 skipped → 1226 + 7 skipped (+4 `tests/test_discrete_re.py`, −1 gap-0 refusal in `test_production_frame.py`; the guard tests now use `tp`). `make lint` clean.
Two `re` terms, one thread: 72.2 s against mgcv's 22.9 s at 10^5, 110.6 s against 20.0 s at 10^6 (finding 0006). Outside 2.5x until the indexed X'WX (next step).

## 2026-12-11 (ninety-fourth slice): PLAN 0.3 slice 1, second step (the production-shaped frame)

`benchmarks/production_frame.py` / `.R` build the production-shaped frame (codes equal to R's up to row 9 x 10^6) and fit the reconstructed formula; `make_fixtures.R` section 58 records the frame, mgcv's fit at 10^5 (1282 coefficients, full rank, scale fixed) and two gaps (`cr` ignores `m`: eta difference 0; ordered by gives `s(age):Smoke_oS`). mgcv: 38.7 s / 838 MB at 10^5, 59.9 s / 1787 MB at 10^6 (finding 0006, tier 1). On Jonathan's answer the formula gained `s(duration, by=Smoke_o)` and a `knots` option.
Tests: 1210 + 7 skipped → 1223 + 7 skipped (+13, `tests/test_production_frame.py`, which lists hgam's refusal of each gap by name). `make lint` clean. Nothing deferred.
Next: slice 2, `re` in the compact design. Jonathan confirmed `exposure_adj` as the prior weight.

## 2026-12-11 (ninety-third slice): PLAN 0.3 slice 1, first step (the dense-design guard)

A discrete fit whose compact design is not ported (today `re`, `te`, `t2`, `tp`) keeps the dense route only while the n x p design is at most `DENSE_DESIGN_BYTES` (64 x `CHUNK_BYTES`, 256 MiB; the test suite's largest is 1.9 MB). Above that, `fit_engine_bam` refuses with `compact_design`'s reason and the estimated size before building it: p is read from the design on `mf0`'s rows. A `re` model at 2 x 10^6 rows with 1000 levels (15 GiB dense) is refused in 1.8 s at a 453 MB peak.
Tests: 1207 + 7 skipped → 1210 + 7 skipped (+3, `tests/test_dense_design_guard.py`). `make lint` clean. No fixture (hgam's guard, no mgcv counterpart). Nothing deferred.
Next: slice 1's second step, the production-shaped frame and formula with mgcv's fits at 10^5 and 10^6. The formula's exact text is not in the repository (see `CONTINUATION.md`).

## 2026-12-11 (PR #107): 0.3 planned (the production specification)

Planning session, no code. Jonathan's private validation run of 0.2.0 on his production formula (8.95 million rows)
failed with a 77.7 GiB allocation: `compact_design` does not port `re`, so `bam_fit._compact_or_none` fell back to
the dense n x p design (p = 1164). Checked the six reported gaps against mgcv 1.9.1 on a 2000-row synthetic frame
(`cr` ignores `m`; an ordered `by` gives one difference smooth; numeric slopes, `re` with a numeric `by` and a fixed
`scale` all fit in discrete `bam`). Wrote the 0.3 section of `docs/PLAN.md` (eight slices), proposed gates in
`docs/PRIORITIES.md` and pointed `CONTINUATION.md` at slice 1.
On the review: rebased on #106, which had also planned a "0.3"; Jonathan put the production specification
first, so threads and the fair benchmark became 0.4. Added the offset-with-weights slice, the 2.5x time gate and
the level counts from his answers.

## 2026-12-11 (PR #106): the 0.3 plan

`docs/PLAN.md` has the 0.3 milestone, "threads and a fair benchmark": a one-machine `bench`, 7000 MB at 3 x 10^7, threads (finding 0004), a four-thread rung for Jonathan to approve, and X beta only if still above 10% after threads. Review nits on #106: this log line, and slice 1 timing hgam alone at 3 x 10^7, so the job stays inside the 6-hour limit. No code change.

## 2026-12-11 (on PR #105): 0.2 done

As Jonathan asked (comment 7620048062): his own-data re-run at `016fd24` is recorded in finding 0003. The CHANGELOG gets the ILEC numbers (0.58 / 0.22 / 0.17 on defaults; 0.47 / 0.20 / 0.16 with `[fast]`) and the 5% memory headroom at 3 x 10^7, and PLAN 0.2 is marked done. His "about 70% more memory" with `[fast]` is the synthetic frame's figure; on ILEC at 10^7 it is +8.5% (4975 / 4585 MB), recorded as such.
No code change. Next: Jonathan merges #105 and tags `v0.2.0`.

## 2026-12-11 (on PR #105): the final ladder recorded

Jonathan's final ladder at `016fd24` (default install, one thread) met every gate. Synthetic frame: 1.09, 0.47 and 1.24 at 10^5, 10^6 and 10^7. At 3 x 10^7 mgcv was killed, and hgam alone took 1082 s at 7807 MB, inside 8192 MB. Whole years at 10^7: 0.17. CHANGELOG and finding 0003 have the table. hgam's `converged` flag at 3 x 10^7 is in the run's artifact, which this session cannot download.
No code change. Next: Jonathan merges and tags `v0.2.0`.

## 2026-12-11 (on PR #105): finding 0005 decided and applied

Jonathan approved the PRIORITIES wording, which is applied. The synthetic frame's default path is held within 2.5x of mgcv, the whole-year frame to no slower (ladder rungs only), and memory to 8 GB under defaults; `[fast]` is held to key results only. A synthetic rung above 2.25x is re-dispatched twice and judged on the median of the three. The one-machine design goes to DEFERRED for 0.3.
- `compare.py` applies those rules, using the new `frame` field in both sides' records (`synthetic`, `whole_years`, `private`). It reports time and memory, without gating them, for `[fast]` or an override.
- `bench.yml` has a `whole_years` input that passes `--whole-years` to both sides.
- Tests: 1206 → 1207 + 7 skipped without Numba. `test_compare_exits_non_zero_on_a_miss` now expects a pass at 2x and a miss at 3x, for the new gate; `test_compare_time_rules_by_frame_and_configuration` is new. `make lint` clean.

## 2026-12-11 (on PR #105): `kernel_all_rows`, the opt-in trade documented, the 0.2 gate proposal

Jonathan's 0.2 decisions: no slice 6; on one thread the default path within 2.5x of mgcv on the synthetic frame, no slower on whole years; `[fast]` opt-in; 8 GB under defaults.
- New `hgam.bam(..., kernel_all_rows=True)`. It needs `[fast]`, and is refused without it, for a model the compact design does not port, or for a value that is not a bool. It puts the compiled kernel on every row, through a context variable.
- `large_frame.py` and `compare_private.py` gain `--kernel-all-rows`.
- README "Speed and memory" and CHANGELOG document the trade. The run-time line in DEFERRED is rewritten. Finding 0005 proposes the PRIORITIES wording and one-job interleaved pairs for the time gate; neither is applied.
- Tests (+4, `tests/test_kernel_all_rows.py`): without Numba 1204 + 5 skipped → 1206 + 7 skipped (the two Numba tests skip); with `[fast]` 1212 passed + 1 skipped. `make lint` clean.

## 2026-12-11 (on PR #105): bench `extras` and `distinct_share` inputs; slice 6 design note

Jonathan's request after slice 5. `bench.yml` gains `extras` (adds `--extra <name>` to the hgam job's `uv sync`) and `distinct_share` (a measurement-only override of `DISTINCT_SHARE` through the new `large_frame.py --distinct-share`). Both default to empty, so default dispatches are unchanged. The second input is needed because `cross_products` takes the `[fast]` kernel only where the row reduction is on, and on the synthetic frame it is off at 10^6 and 10^7: `extras=fast` alone would time the default path. The JSON records `kernel` and `distinct_share`, and `compare.py` prints them. Checked at 10^5 with `fast` installed: the kernel engaged, eta moved 8.5e-7, and the fit took 5.6 s against 6.7 s.
Finding 0004: the slice 6 design note (a thread pool over `XWXd` sub-blocks, as mgcv's OpenMP loop does, identical to one thread) and the draft PRIORITIES wording for a k-thread rung. Neither is applied.
Tests: 1203 + 5 skipped → 1204 + 5 skipped (+1). `make lint` clean. No engine change.

## 2026-12-10 (ninety-second slice, on PR #105): PLAN 0.2 slice 5, compression

On Jonathan's decision after the tier-3 misses. `_unique_rows` has a 1-d sort for one column (it was `np.unique(axis=0)` on n x 1, about 10 s a call at 10^7) and text ranks with a mixed-radix key for several columns. `compress_covariates` drops its third call. Measured first, as he asked: the distinct share and hgam's and mgcv's profiles at 10^7 (finding 0003).
Tests: 1188 + 5 skipped → 1203 + 5 skipped (+15, `tests/test_unique_rows.py`, the new function against the old one exactly). `make lint` clean. Every fixture test unchanged.
Compression at 10^6: 14.7 → 1.0 s; at 10^7: 249.9 → 20.4 s (tier 1, synthetic). Fit 120 → 106 s and 1418 → 1136 s. Results identical.
Next: Jonathan re-dispatches `bench` at 10^6 and 10^7, then decides on the rest of the 10^7 fit (X'WX, X beta). Tag held.

## 2026-12-09 (ninety-first slice, follow-up on PR #105): macOS memory readings in the benchmarks

Jonathan's comment 7550942713: the benchmarks read peak RSS only the Linux way. `large_frame.maxrss_mb` now reads `ru_maxrss` as bytes on macOS and KB on Linux. `large_frame.R`'s `peak_rss_mb` keeps `VmHWM` where `/proc` exists, and elsewhere reads the current RSS from `ps`, a lower bound on the peak. The docstring now names `VECLIB_MAXIMUM_THREADS=1`. The review nit is fixed as well: a row of empty cells, or a line of spaces, is refused, not skipped, as `read.csv` does. Jonathan's small-frame timings are recorded in `DEFERRED.md`.
Tests: 1185 + 5 skipped → 1188 + 5 skipped (+3, `tests/test_benchmarks.py`). `make lint` clean. Fixtures regenerate unchanged. Linux output is unchanged.

## 2026-12-06 (ninety-first slice): PLAN 0.2 slice 8, second step (0.2.0 release prep)

PR #104 merged under `auto_merge` (conditions in a PR comment). Its review's two nits are fixed here: both readers refuse non-finite cells (R's too: `is.finite`, not `anyNA`), and the Python reader skips blank lines and pads short rows as `read.csv` does (section 57 checks R's reader the same way). `CHANGELOG.md` has a 0.2.0 section; `hgam.__version__` and the README say 0.2.0.
Tests: 1181 + 5 skipped → 1185 + 5 skipped (+4, `tests/test_benchmarks.py`). `make lint` clean. Fixtures regenerate unchanged.
No key result moved (no engine change).
Waiting on Jonathan: the tier-3 `bench` ladder (slice 7), his `compare_private.py` run on his own data, then merge and tag `v0.2.0`.

## 2026-12-06 (ninetieth slice): PLAN 0.2 slice 8, first step (`benchmarks/compare_private.py`)

PR #103 merged under `auto_merge` (conditions in a PR comment; the proxy refused deleting its branch). New `benchmarks/compare_private.py` and `compare_private.R`: both read a CSV, code factors in C-locale order, refuse missing values, fit the exit formula, and print only `compare.py`'s gate table. `make_fixtures.R` section 57 records mgcv's reader and fit of the 4000-row frame (tier 1, mgcv 1.9.1).
Tests: 1174 + 5 skipped → 1181 + 5 skipped (+7, `tests/test_benchmarks.py`). `make lint` clean. No other fixture changed.
Key results on section 57: every `compare.py` key-result gate passes. End to end on a whole-year CSV of 10^5 rows (tier 1, one thread): eta 1.7e-9, se 1.2e-8 rel, edf 3.6e-6 of gate; time 5.5 s against 3.7 s (the time gate is measured at 10^6 and above), peak RSS 165 / 275 MB.
Next: 0.2.0 changelog and version with the confirmation question for Jonathan. Jonathan answered Q1 on #103: (a), dispatch `bench` at all four rungs.

## 2026-12-06 (eighty-ninth slice): the fit's memory at 3 x 10^7, fourth step (the gate's own number)

PR #102 merged under `auto_merge` (conditions in a PR comment; the proxy refused deleting its branch). `large_frame.py`'s `peak_rss_mb` at 3 x 10^7 (whole years, tier 1) was 8422 MB on main, over the 8192 MB gate; `_numeric` now borrows float64 columns read-only instead of copying them, and the fit copies only what it stores (`gam_model.owned`).
Tests: 1171 + 5 skipped → 1174 + 5 skipped (+3, `tests/test_fit_memory.py`). `make lint` clean. No fixture change; at 3 x 10^7 eta, se, sp, edf, rank equal main's, and at 10^5 both frames are main's bit for bit.
`peak_rss_mb` at 3 x 10^7: 8422 → 7278 MB (gate 8192). Fit peak at 10^6: 370 / 362 → 332 / 325 MB (whole years / synthetic).
Next: PLAN 0.2 slice 8 (`compare_private.py`); asked Jonathan to dispatch `bench` for the tier-3 ladder.

## 2026-12-06 (eighty-eighth slice): the fit's memory at 10^7, third step (`k` as int32)

PR #101 merged under `auto_merge` (conditions in a PR comment; the proxy refused deleting its branch). `stack_index` gives int32 `k` when its values fit; `xbd`, `xwxd` / `xwyd`, `diagxvxd` take int32 or `intp` `k` without a copy (`_index_matrix`). PR #101's nit done: the in-place family pieces take 0-d and broadcast inputs again.
Tests: 1166 + 5 skipped → 1171 + 5 skipped (+5, `tests/test_fit_memory.py`; one assertion changed from `intp` to int32). `make lint` clean. No fixture change; fit and predict at 10^5 equal main's bit for bit on both frames, with and without Numba.
Fit peak RSS, one thread: 10^6 414 / 405 → 372 / 362 MB; 10^7 2824 / 2738 → 2646 / 2647 MB (whole years / synthetic). Measured at 3 x 10^7, whole years: 7720 MB against the 8192 MB gate (tier 1, `predict_large.py`).
Next: the gate's own measurement at 3 x 10^7 (`large_frame.py`), then slice 8 unless it misses.

## 2026-12-06 (eighty-seventh slice): the fit's memory at 10^7, second step (fewer n-vectors, bit for bit)

PR #100 merged under `auto_merge` (conditions in a PR comment; the proxy and the classifier refused deleting its branch). Binned covariates read from `mf0` and `k` (`binned_frame`, after `bam_fitd`), `k` in one allocation (`stack_index`), `distinct_rows`' key in place, `bam_fitd`'s `z` / `w` in place and `eta0` / `mu0` as references, binomial deviance / variance and cloglog link in place.
Tests: 1153 + 5 skipped → 1166 + 5 skipped (+13, `tests/test_fit_memory.py`). `make lint` clean. No fixture change; the fit and predict at 10^5 equal main's bit for bit on both frames.
Fit peak RSS, one thread: 10^6 454 / 453 → 401 / 392 MB; 10^7 3239 / 3239 → 2822 / 2736 MB (whole years / synthetic). Projected 3 x 10^7: 8.5 / 8.2 GB, still over the 8 GB gate.
Next: `k` as int32 through every consumer (about 32 bytes a row).

## 2026-12-05 (eighty-sixth slice): the fit's memory at 10^7, first step (term states on `mf0`)

No open PR. tracemalloc at 10^6: the fit's peak was `fit_term_state` building every cr / ti margin's n x k design on the data rows only to take `colMeans` over `mf0`; it now builds on `mf0`'s rows in a constraint frame (`Z` bit for bit main's).
Tests: 1152 + 5 skipped → 1153 + 5 skipped (+1, `test_term_states_take_the_constraint_without_the_data_rows_design`; fails on main). `make lint` clean. No fixture change; no result changes.
Fit peak RSS, one thread: 10^6 767 / 729 → 455 / 454 MB; 10^7 6020 / 5906 → 3239 / 3239 MB (whole years / synthetic). Projected 3 x 10^7: about 9.7 GB, still over the 8 GB gate.
Next: `k` as int32 without the copy, `discretise_frame`'s copy, P-IRLS working vectors.

## 2026-12-05 (eighty-fifth slice): 0.2 slice 4, step 3, the 10^7 measurement and chunked `diag_xvx`

PR #98 merged under `auto_merge` (second slice of this run). Profile at 10^6 (synthetic): 66 of 77 s of predict in NumPy `diagxvxd`; `CompactDesign.diag_xvx` over every term now uses chunked dense rows (1.29 s against 69.4 s, 1.6e-11), `diagxvxd` kept for `lt`/`rt`. `benchmarks/predict_large.py` added. PR #98's 0-row nit is a DEFERRED line.
Tests: 1149 + 5 skipped → 1152 + 5 skipped (+3, `test_diag_xvx_over_every_term_is_diagxvxd_by_chunked_rows`). `make lint` clean. No fixture change; diag(XVX') still within 1e-8 of section 56.
10^7, one thread: fit 330 / 1370 s, peak 6.0 / 5.9 GB; predict 92 / 176 s, peak 2.7 / 2.9 GB (whole years / synthetic; times inflated by a concurrent `make test`). The fit peak puts the 8 GB gate at 3 x 10^7 at risk (about 18 GB if linear).
Next: split the fit's peak at 10^7 by allocation and bring it under the gate.

## 2026-12-05 (eighty-fourth slice): 0.2 slice 4, step 2, `predict.bamd` through the compact design

PR #97 (step 1) merged under `auto_merge` (conditions checked in a PR comment; the proxy refused deleting its branch). Ported `predict.bamd`'s path: `predict_index` (`discrete.mf` on newdata, unpadded, unshuffled), `predict_compact_design` (marginals from the fit's term states, `drop` from the pivot), `GamFit._predict_bamd` (eta by `xb`, se by `diag_xvx(Vp)`); models with terms `compact_design` does not port keep the dense route.
Tests: 1141 + 5 skipped → 1149 + 5 skipped (+8 in `tests/test_predict_bamd.py`). `make lint` clean. No fixture change.
Section 15 vs mgcv unchanged in gate: 15a eta 6.9e-8, se 8.1e-7 rel; 15b 2.3e-8, 2.0e-7 (tier 1; gates 1e-3 abs, 1% rel). Compact vs dense route: eta 6e-15, se 3.2e-13 rel. 10^6 new rows, one thread: 10.7 s / 177 MB against 35.7 s / 2052 MB (tracemalloc peak).
Deferred: `type="terms"` / `"lpmatrix"`. mgcv's discrete predict does not chunk rows (`block.size` reaches only the model frame). Next: the 10^7 memory measurement and a predict profile.

## 2026-12-05 (eighty-third slice): 0.2 slice 4, step 1, `diagXVXd`

No open PR. Ported `diagXVXd` / `workXVXd` (misc.r) over `diagXVXt` (discrete.c) as `hgam.engine.discrete_ops.diagxvxd` (dense marginals, `drop`, `lt`/`rt`, `lpip`), plus `CompactDesign.diag_xvx` on the distinct rows. Fixture section 56 (56a exit design with `vcov(b14)`, `lt = rt` and rectangular; 56b te / factor-by with mgcv's `drop` and `vcov(b52)`); every other fixture regenerates byte for byte.
Tests: 1136 + 5 skipped → 1141 + 5 skipped (+5 in `tests/test_discrete_diagxvxd.py`). `make lint` clean.
diag(XVX') vs mgcv: 1.8e-14 (56a), 8.0e-15 (lt), 1.3e-14 (lt/rt), 4.4e-15 (56b), tier 1 mgcv 1.9.1, gate 1e-8; on hgam's own compact design of the exit frame within the gate, reduction vs full rows 1e-12, drop vs dense 1e-11.
Deferred (one line): sparse marginals, threading, `ijXVXd`. Next: step 2, discrete `predict` through the compact design (eta by `xb`, se by `diag_xvx`).

## 2026-12-05 (eighty-second slice): 0.2 slice 3c, step 3b, the compiled `XWXd` kernel in the fit

No open PR. `hgam.engine._xwxd_numba` (Numba loops of `XWXijs` / `indReduce` / `singleXty` / `tensorXty`), extra `fast`, CI job `test-fast`; with Numba, `xwxd` / `xwyd` use the loops and `CompactDesign.cross_products` takes them with `drop`. First wiring was slower (index-column copies and lead rebuilds per call); now kept in the cache.
Tests: 1132 → 1140 with Numba; 1135 + 5 skipped (Numba-only) without. `make lint` clean. No fixture change. Section 53 X'WX via kernel within 1e-8 (tier 1); vs NumPy loops 1e-12; exit fit vs chunked eta < 1e-8.
10^6, one thread: whole years 20.1 s vs 25.1 s; synthetic 88.4 s vs 85.8 s, peak 1085 vs 853 MB. Q1 for Jonathan (memory; recommend kernel only where rows are reduced). PR waits for Jonathan (`.github/` change).
Review of f481ef1 (Needs discussion): Should fix 1 fixed (docstrings now say the loops make one pass per term pair where `XWXd0` makes one per sub-block, a departure in loop structure); its accumulator note added to Q1. Tests unchanged.
Jonathan accepted Q1 (option (d) plus the cache stamped once): kernel only with `rows` set; `_k_rows` read-only, hashed once. Whole years 10^6 20.6 / 19.4 s vs 22.3 / 22.7 s; synthetic identical with and without Numba. `test` CI red on a flat-ridge route check (also red on main at 440b1f5); commented; Jonathan asked to widen it, now `atol=5e-6`.


## 2026-12-05 (from Jonathan's session): the whole-year frame, root cause and fix

Installed R 4.3.3 with mgcv 1.9.1 and reproduced: mgcv fits the whole-year frame at 2 x 10^4; hgam stopped with a non-finite deviance (cloglog `mu = 1` exactly in 13 rows at an overshooting step). Ported R's logit, cloglog and log link functions (`make.link`, family.c) into `gam_family`; section 55 holds them at the extremes and the whole-year fit at 2 x 10^4; `--whole-years` added to both benchmark scripts.
Tests: 1122 → 1127 (+5 in `tests/test_family_links.py`). `make lint` clean. Every other fixture regenerates byte for byte. Whole years, tier 1, on the final head: eta 5.9e-7, se 2.1e-5, edf 2.1e-4 at 2 x 10^4; at 10^6 hgam 30.0 s / 759 MB against mgcv 49.2 s / 919 MB (medians of three), eta 9.5e-9. One hgam-vs-hgam tolerance moved (`test_discrete_rank_pivot`, flat ridge, 1e-6 to 2e-6): question on the PR. CI then showed the 4000-row synthetic fit stopping on a non-positive-definite Hessian on its runners; ported `Sl.fitChol`'s pivoted Cholesky and `Rrank` (section 55c). 1129 tests pass on 3.13 and 3.14. Review nit (PR #95): logit and cloglog `d2mu_deta2` now go through `fix.family.link`'s `d2link` at R's bounded `mu`, so the observed weight's `g''/g'` is gam.fit3's at the bounds too (section 55a, 3.7e-15); 1132 tests.
## 2026-12-04 (eighty-first slice): 0.2 slice 3c, step 3a, the distinct-row reduction in the fit

Merged PR #93 under `auto_merge` (six conditions in a comment on #93; the proxy refused deleting its branch). `compact_design` sets `rows = distinct_rows(k, ks)` (data order) when at most 0.9 of rows are distinct; `cross_products` and `xb` run on the distinct rows (hgam's step; Jonathan's option (c)).
Tests: 1114 → 1122 (+8 in `tests/test_discrete_rows.py`; one existing test sets `rows=None` where it cuts `k` to 300 rows). `make lint` clean. No fixture change. Products vs dense 9e-16; exit fit x 3 vs `rows` unset eta 9.2e-8, edf 6.2e-9.
Tier 1 one fit: integer 10^5 5.2 to 5.8 s vs 7.0 to 7.5 s (eta 2.4e-10); synthetic 10^6 bit for bit main's. CI's first run failed (reduction on every design tipped two near-limit fits on 3.14); fixed by the share rule. Integer frame fails at 2e4 and 10^6 on main too (DEFERRED, carried). Next: 3b, or that failure first with R.

## 2026-12-04 (on PR #93, review follow-up): Q1 decided, review nits done

Jonathan decided Q1: option (c), the row reduction as the next slice, then the Numba kernel in an optional extra `fast` with one CI job. Recorded in `CONTINUATION.md`.
Nits: `xwxd`'s `cache=` now records `k`'s shape and digest and refuses another `k` (test added); `xwx_paths.py` prints the AttdAge x PolYear pair share (0.9505 and 0.0192 at 10^5, as the finding's table).
Tests: 1114 → 1114 (the refusal is an assertion in the existing cache test). `make lint` clean. Next: step 3a, the row reduction.

## 2026-12-04 (on PR #93, Jonathan in a development session): the `XWXd` kernel measured

Jonathan asked for option (c) to be measured and penciled in. `benchmarks/xwx_kernel.py`: `_xwx_ij`'s branches with the O(n) accumulation in Numba (not a dependency; installed in the session only). No fit change; finding 0003 has the table.
Tests: 1114 → 1114. `make lint` clean. Kernel vs chunked within 1.2e-14 / 2.8e-14: 10^6 one thread 1.25 vs 1.62 s (synthetic), 0.69 vs 1.55 (integer); 4 threads 0.45 vs 1.11, 0.23 vs 0.99; 10^7 4 threads 6.2 vs 10.7, 2.25 vs 10.4; with the row reduction 0.126 s (integer, 10^6).
Review nit `298028b` 1 fixed (2.7 to 3.1), `af3befe` 2 half fixed (claim scoped; pair share still not printed); `af3befe` 1 (cache guard) open.
Q1 updated: row reduction then kernel in an optional extra `fast` (recommended). Next: per Jonathan's answer; the kernel is CONTINUATION's step 3.

## 2026-12-04 (eightieth slice): 0.2 slice 3c, step 2, the per-design choice of `xwxd`, measured

No open PR. `xwxd` keeps each index-column pair's structure between calls (`cache=`, experiment variant 2); `benchmarks/xwx_paths.py` times chunked, `xwxd` and a distinct-row reduction. No fit change.
Tests: 1113 → 1114 (+1, the pair cache vs section 53 at 3.2e-15 and unchanged across calls). `make lint` clean. No fixture change.
Tier 1, one X'WX + X'Wz: `xwxd` 2.6 to 3.1x slower than chunked at 10^6 and 10^7, pair share 0.63 to 0.0002: no threshold. Distinct-row reduction 0.234 vs 1.47 s on integer ages at 10^6, equal on the synthetic frame; all routes within 2.9e-14.
Q1 for Jonathan: wire the row reduction (recommended), or close step 2 as is. Next: per his answer.

## 2026-12-04 (follow-up on PR #92): Q1 decided

Jonathan answered Q1 in the development session: option (a), keep `atol=1e-6` on the route-equivalence check; such widenings need no question. Recorded in `CONTINUATION.md` and the PR body. No code change; tests unchanged at 1113.

## 2026-12-04 (seventy-ninth slice): 0.2 slice 3c, step 1b, rest, no n x p design in the discrete fit

No open PR. Where the compact design is ported, `fit_engine_bam` builds the penalties on `mf0` (as `gam.setup(..., data = mf0)`; new section 54) and never forms `x`: `bam_fitd(None, compact=)` takes X beta by `Xbd`; `DENSE_REFERENCE` is the tests' dense route.
Tests: 1108 → 1113 (+5 in `tests/test_discrete_no_design.py`). `make lint` clean. Section 54 S vs mgcv 2.1e-10 (data rows 6.0e-2); Xbd vs x @ beta route eta 1.6e-9; exit fit eta 8.2e-8, se 7.2e-7, edf 1.4e-6; sp vs mgcv 6.8e-3 (main 5.6e-2). Every other fixture byte for byte; 30 margins rose at rounding level, 21 fell.
Tier 1: peak RSS 10^6 761 vs 3401 MB, 10^5 193 vs 496 MB; time within noise. One route-equivalence check widened 1e-8 → 1e-6 (flat fREML direction; Q1 for Jonathan). Next: step 2, the per-design xwxd choice.

## 2026-12-04 (seventy-eighth slice): 0.2 slice 3c, step 1b, first part, rank pivot and per-term edf without `x`

No open PR. Where the compact design is ported, `fit_engine_bam`'s rank pivot and warning read X through `CompactDesign.r_factor` (TSQR of X N, `pivot_kept`) and the per-term edf's X'WX through `cross_products`; `design["x"]` is still built and used for X beta.
Tests: 1101 → 1108 (+7 in `tests/test_discrete_rank_pivot.py`). `make lint` clean. No fixture change. Same pivoted columns and warning as the dense route on a rank-deficient `f + s(x) + s(f, x, bs="sz")` discrete fit; edf at the same fit 1.7e-11; r_factor singular values vs dense below 1e-10 rel.
Tier 1 time, one fit: 10^5 7.30 s vs main 7.68 s; 10^6 86.3 s vs 91.2 s; peak RSS 3392 vs 3491 MB; eta and se identical to main at both sizes, edf 8.4e-10. Next: step 1b's rest (skip building x; X beta from the compact design).

## 2026-12-03 (seventy-seventh slice): 0.2 slice 3c, step 1a, chunked dense X'WX from the compact design

No open PR. `bam_fitd(..., compact=)` forms X'WX / X'Wz by `CompactDesign.cross_products` (4 MB row blocks gathered from the compact design; hgam's substitution for `XWXd`, decided on PR #89); `fit_engine_bam` wires it, sharing `discrete_index`, pivoted columns as `drop`. X beta stays `x @ coef`: `xbd` made the fit 10% slower at 10^6 (finding 0003).
Tests: 1093 → 1101 (+8 in `tests/test_discrete_xwxd.py`). `make lint` clean. No fixture change. Chunked vs dense X'WX 7.2e-17, X'Wz 1.5e-15 rel (1e-12); fit vs dense path eta 1.4e-9 rel, edf 3.7e-7 abs; every fixture margin in gate, 19 of 415 rose at rounding level (largest Ve diag 8.5e-5 to 9.2e-5, gate 1e-2), 30 fell.
Tier 1 time, one fit: 10^5 7.5 to 8.2 s vs dense 6.8 to 7.8 s; 10^6 92.1 s vs 80.9 / 93.3 s; peak RSS 3.47 GB vs 3.42 GB. Next: step 1b (no n x p design; X beta from the compact design is the open cost).

## 2026-12-02 (seventy-sixth slice): 0.2 slice 3c attempted, not merged

Merged PR #88 under `auto_merge` (six conditions listed on #88). Switched `bam_fitd` to `xwxd` / `xwyd` / `xbd` on `compact_design`: correct (1094 passed, every margin in gate; 14 of 415 rose at rounding level, 34 fell), but one fit took 15 to 26 s against 8 to 10 s dense at 10^5, and 259 s against 91 s at 10^6, under three accumulation schemes.
Cause: unique index pairs are 0.95 n and 0.63 n at those sizes; NumPy cannot fuse XWXijs's per-sub-block passes as mgcv's C does. Code discarded; finding 0003 has the table. Docs-only PR with Q1 for Jonathan (per-design switch, compiled kernel, or measure at 10^7 first).
Tests: unchanged (1093). Review follow-up: Jonathan decided Q1 on #89 (2026-12-03), option (d): chunked dense X'WX, compact where unique pairs are few. Then, at Jonathan's request: step 1 split into 1a (chunked products) and 1b (no n x p design: pivot from X'X, edf, the fit's stored design), and the three variants archived on `experiment/0.2-3c-compact-bam-fitd`. Next: 3c step 1a.

## 2026-12-02 (seventy-fifth slice): 0.2 slice 3b, `XWXd` / `XWyd`

No open PR. Ported `XWXd` (misc.r over `XWXd0`, `XWXd1`, `XWXijs`, `indReduce`, `Ztb`) and `XWyd` (over `singleXty`, `tensorXty`) as `hgam.engine.discrete_ops.xwxd` / `xwyd` / `ztb`; `bam_fitd` unchanged (slice would pass 600 lines). PR #86 nit done: `xbd(lt=[])` is an `HgamValidationError`.
Tests: 1085 → 1093 (+8 in `tests/test_discrete_xwxd.py`). `make lint` clean. Every other fixture regenerates byte for byte. Tier 1 (mgcv 1.9.1), section 53: X'WX 3.3e-15, X'Wy 1.5e-15, lt = rt 3.3e-15, X'Wy over lt (with drop) 4.7e-15, on hgam's compact design 3.2e-15; vs hgam's dense X'WX 5.8e-16, X'Wz 1.5e-15 (gate 1e-8).
Found: mgcv's `XWXd` with `lt` but no `rt` dies with SIGFPE, and with `lt != rt` it disagrees with its own full X'WX (109%), so the rectangular form is refused (DEFERRED). Next: 3c, switch `bam_fitd`.

## 2026-12-02 (seventy-fourth slice): 0.2 slice 3a, the compact design

Merged PR #86 (`Xbd`) under `auto_merge` after checking SETTINGS' six conditions (comment on #86; the proxy refused deleting its branch). Ported bam's `if (discretize)` block (bam.r) as `hgam.frontend.discrete_design.compact_design`, over `discrete_index` (`discrete.mf`'s `k`, columns and `nr`; `discrete_model_frame` now wraps it). cr, numeric-by cr, cr ti, sz, factor mains and two-factor interactions; everything else refused by name. No fit change.
Tests: 1083 → 1085 (+2 in `tests/test_discrete_design.py`). `make lint` clean. No fixture change. Tier 1 (mgcv 1.9.1), section 52a: structure, `kd`, `lpip`, `v` and labels exact in mgcv's row order, `Xd` 5.4e-15 rel; `xbd` on it vs hgam's eta 9.5e-16, vs `Xbd` with mgcv's coefficients 1.6e-15 (gate 1e-8).
52b not held (te and factor-by refused; its data are not in the fixture). Next: 3b, `XWXd` / `XWyd`.


## 2026-12-02 (seventy-third slice): 0.2 slice 2, `Xbd`

No open PR (#85 merged). Ported `Xbd` (misc.r) with `singleXb`, `tensorXb`, `tensorXj` and `Zb` (discrete.c) as `hgam.engine.discrete_ops.xbd`; sparse marginals and multi-column indices (summation convention) are refused by name. Section 52 calls `mgcv:::Xbd` on `bam(..., fit = FALSE)`'s compact design: 52a the exit fit (qc 0 and -1), 52b a te + factor-by s/te fit (qc 1, three marginals, mgcv's own `drop`). No change to `bam_fitd`.
Tests: 1076 → 1083 (+7 in `tests/test_discrete_ops.py`). `make lint` clean. Every other fixture regenerates byte for byte. Tier 1 (mgcv 1.9.1): X beta vs `Xbd` 5.7e-15 rel, with `lt` 7.5e-15, two-column beta 7.4e-15; vs hgam's dense `X @ beta` on the exit fit 2.4e-15 (gate 1e-8).
Found on the way: that comparison needs mgcv's factor level order (`Factor(values, levels)`); with plain strings hgam sorts FaceSize to ("High", "Low") and its coefficients are in another gauge (2.3e-2). Next: slice 3, `XWXd` / `XWyd`.

## 2026-12-02 (seventy-second slice): 0.2 slice 1, Measure

No open PR. Added `benchmarks/large_frame.py`, `large_frame.R` and `compare.py`. The R and Python frames are the same integer-arithmetic frame, checked exactly against section 51 at the first rows and at rows near 3e7. Finding 0003 has the tier 1 table and the profile. No engine change. `make lint` now covers `benchmarks/`.
Tests: 1071 → 1076 (+5 in `tests/test_benchmarks.py`). `make lint` clean. `make fixtures` reproduces every committed fixture byte for byte. Tier 1 (mgcv 1.9.1), n = 4000: eta 5.6e-7, se 4.3e-6 rel, edf 5.4e-4 of the gate, structure and rank exact. At 10^5 and 10^6 every key result is in gate. hgam / mgcv time is 1.24 and 1.04, and peak memory is 499 / 289 MB and 3433 / 865 MB.
Review follow-up (cde7103), at Jonathan's request: `gc.collect()` now runs before each timed hgam fit (the review nit), and `bench.yml`'s compare step has `shell: bash`, so `pipefail` holds. Because `.github/` changed, the PR waits for Jonathan's merge. Next: slice 2, `Xbd`.

## 2026-12-02 (from Jonathan's session): the 0.2 plan, speed and large data

0.1.0 released 2026-12-01 (PyPI, GitHub release `v0.1.0`). Measured the discrete fit on the exit frame tiled to 4 000 / 40 000 / 400 000 rows: 0.9 / 3.2 / 33 s, 0.11 / 0.23 / 1.0 GB peak, linear in n; profile at 200 000: 54% dense X'WX, 23% `np.unique` in compression. Wrote `docs/PLAN.md` "0.2" (definition of done, stop rules, benchmark contract, eight slices), the run-time and memory gates and the smooth-term rows in `docs/PRIORITIES.md`, the retired-test rule in `PR_REVIEW.md`, and `.github/workflows/bench.yml` (dispatch only). No code change.
Tests: unchanged (1071). Next: slice 1, Measure.
## 2026-12-01 (seventy-first slice, from Jonathan's session): the 0.1.0 release slice (PLAN step 4)

Version 0.1.0 single-sourced in `hgam.__version__`; `CHANGELOG.md`; sdist trimmed to the package (7.3 MB to 0.23 MB); README install section and absolute links; `.github/workflows/release.yml` (tag check, tests, `uv build`, `twine check --strict`, PyPI trusted publishing in environment `pypi`, GitHub release with the changelog section). No ported code changed.
Tests: 1068 → 1071 (+3 in `tests/test_packaging.py`). `make lint` clean. Built locally: wheel and sdist pass `twine check --strict`; METADATA says version 0.1.0 and License-Expression GPL-2.0-or-later.
Nothing published: Jonathan registers the trusted publisher, merges, and pushes tag `v0.1.0`.

## 2026-11-30 (seventieth slice): README usage section, run and held to mgcv (PLAN step 4, first step)

No open PR (PR #81 merged). README.md gains "Usage": a REML `gam`, `predict` with se and a discrete `bam` on `y ~ s(x, bs="cr", k=10) + s(g, x, bs="sz", k=10, xt=list(bs="cr"))`, on a frame from integer arithmetic that R rebuilds exactly (section 50; a first Weyl-sequence frame put one sz sp at 10^-3 in mgcv and at hgam's lower bound, so it was replaced as an example, not a finding). `tests/test_readme.py` runs every python block and checks its printed output.
Tests: 1063 → 1068 (+5 in `tests/test_readme.py`). `make lint` clean. Tier 1 (mgcv 1.9.1): gam eta 6.8e-8, edf 1.3e-6, predict 2.9e-8, se 5.3e-8 rel; bam eta 6.2e-15, edf 2.6e-13, predict 2.3e-15, se 1.2e-14 rel. Structure and coefficient names exact.
Asked: Q1, the first release; Jonathan chose option (b), GitHub tag plus PyPI (2026-12-01), recorded in CONTINUATION. Nothing published.

## 2026-11-30 (sixty-ninth slice): unused factor levels dropped as mgcv does (PLAN step 3 follow-up)

Merged PR #80 after checking all six SETTINGS conditions (branch delete refused by the proxy). Ported `model.frame(drop.unused.levels = TRUE)` as `gam`/`bam` call it: `_factor_coding` drops a `Factor`'s stated levels that have no rows, keeping the stated order (a value outside the stated levels is still refused). Section 49 (levels `e, a, b, c, d` with `e`, `d` empty; factor + factor-by cr; REML gam and discrete bam). PR #80's nit carried: `test_discrete_ts_is_built_on_the_padded_frame` reads `tp_terms`.
Tests: 1058 → 1063 (+5 in `tests/test_unused_factor_levels.py`). `make lint` clean. Tier 1 (mgcv 1.9.1): levels kept exact (`a, b, c`), structure exact, eta 1.2e-11, se 2.0e-11, edf 2.3e-7 of the gate, predict 1.9e-11 / se 1.8e-11.
Deferred: DEFERRED's unused-level line now says ported. Next: PLAN step 4 (packaging), asking first.

## 2026-11-30 (sixty-eighth slice): carried nits, nthreads and section 30's tp frame (PLAN step 3 follow-up)

PR #79 (sixty-seventh slice) was already merged. `resolve_nthreads` now follows `bam`'s order: a length-1 vector is a scalar (`rep(nthreads, 2)`), then non-finite or below 1 becomes 1 (0.5 → 1), then the whole-number check (PR #34 nits). Section 30's `tp_disc_extra` records `tp_terms` (shift and Xu of every tp/ts smooth) and `test_discrete_tp_is_built_on_the_padded_frame` checks each, both of 30b's (PR #58 nit).
Tests: 1058 → 1058 (assertions added inside two existing tests). `make lint` clean. Tier 1 (mgcv 1.9.1): shift 2.9e-14, Xu 5.1e-15 relative, worst on 30b's second tp smooth s(z) (gate 1e-8).
Deferred: nothing new. Next: refuse an unused factor level by name (PR #35 nit).

## 2026-11-30 (sixty-seventh slice): supplied knots on tp and ts, REML gam and discrete bam (PLAN step 3)

Merged PR #78 after checking all six SETTINGS conditions (branch delete refused by the proxy). Ported `tprs_setup`'s knot branch (tprs.c) into `tp_construct(knots=)`, with its `pure_knot` branch and mgcv's `QT` (matrix.c) for exactly k knots; `tp_term_basis` / `api` carry it for tp and ts, by or not. Section 48 (48a 20 knots, 48b k knots, 48c ts, 48d numeric and factor `by`).
Tests: 1041 → 1055 → 1058 (+15 in `tests/test_tp_knots.py`, +3 on the PR #79 review: 48e, k distinct values without knots; −1, `test_knots_on_a_tp_smooth_are_not_ported`, replaced by `test_tp_knots_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): basis 1.8e-10 in mgcv's gauge, Xu/shift 1.1e-15, eta 7.0e-12, se 2.2e-11, edf 4.2e-6 of the gate, predict 7.3e-12.
Deferred: tp knots mgcv ignores (more than n, fewer than k) are refused. Next: carried nits (threads, section 30b shift).

## 2026-11-30 (sixty-sixth slice): supplied knots on ps, REML gam and discrete bam (PLAN step 3)

Ported `smooth.construct.ps.smooth.spec`'s knot branch as `ps_knots` (a two-value range, which must include the data, spaced over as the data range is; or k + 4 values as given; with mgcv's "no information" warning); `ps_basis` / `ps_term_basis` / `api` carry it, and `TermSpec` and `api` no longer refuse knots on ps. Section 47 (47a range, 47b uneven full vector, 47c both with numeric and factor `by`; smoothCon basis, REML gam and discrete bam).
Tests: 1023 → 1039 → 1041 (+18 in `tests/test_ps_knots.py`, two added on the PR #78 review: unsorted full knots refused, the "no information" warning held; the knots assertions in `test_ps_refusals_name_what_is_missing` replaced by `test_ps_knots_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): knots/X/S 1.7e-15, knots used 1.0e-16, eta 2.5e-9, se 6.2e-10, edf 2.9e-6 of the gate, predict 4.1e-9 / se 9.8e-10.
Deferred: nothing new (DEFERRED's ps line no longer lists supplied knots). Next: supplied knots on tp.

## 2026-11-30 (sixty-fifth slice): supplied knots on cc, REML gam and discrete bam (PLAN step 3)

Merged PR #76 after checking all six SETTINGS conditions (branch delete refused by the proxy). Ported `smooth.construct.cc.smooth.spec`'s knot branch as `cc_knots` (a two-value range placed with the data, or k values as given); `cc_basis` / `cc_term_basis` / `api` carry it, and `TermSpec` and `api` no longer refuse knots on cc. Section 46 (46a range, 46b full vector, 46c both with numeric and factor `by`; smoothCon basis, REML gam and discrete bam; 46c added on the PR #77 review).
Tests: 1008 → 1023 (+15 in `tests/test_cc_knots.py`; the knots assertions in `test_cc_refusals_name_what_is_missing` replaced by `test_cc_knots_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): knots/X/S 3.9e-15, knots used 3.4e-16, eta 2.2e-8, se 2.3e-11, edf 5.4e-7 of the gate, predict 1.8e-8 / se 1.9e-11.
Deferred: nothing new (DEFERRED's cc line no longer lists supplied knots). Next: supplied knots on ps.

## 2026-11-30 (sixty-fourth slice): `by=` on cc, REML gam and discrete bam (PLAN step 3)

Lifted the parser's and `TermSpec`'s refusals of `by=` on cc; `build_python_cc_term` gains ps's by handling, and `fit_term_state` / `predict_term_design` follow. Section 45 (45a numeric by, 45b factor by; REML gam and discrete bam, with and without select). `by=` is now ported on every basis in scope.
Tests: 999 → 1008 (+9 in `tests/test_cc_by.py`; the `by=` assertions in `test_cc_refusals_name_what_is_missing` replaced by `test_cc_by_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): eta 6.3e-9, se 7.9e-12, edf 1.6e-4 of the gate, predict 4.7e-9 / se 7.7e-12.
Deferred: nothing new (DEFERRED's cc line no longer lists `by=`). Next: supplied knots on cc.

## 2026-11-30 (sixty-third slice): `by=` on ps, REML gam and discrete bam (PLAN step 3)

Merged PR #74 after checking all six SETTINGS conditions (branch delete refused by the proxy). Lifted the parser's and `TermSpec`'s refusals of `by=` on ps; `build_python_ps_term` gains tp's by handling, and `fit_term_state` / `predict_term_design` follow. Section 44 (44a numeric by, 44b factor by; REML gam and discrete bam, with and without select).
Tests: 990 → 999 (+9 in `tests/test_ps_by.py`; the `by=` assertions in `test_ps_refusals_name_what_is_missing` replaced by `test_ps_by_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): eta 1.0e-11, se 4.5e-11, edf 4.9e-5 of the gate, predict 1.5e-11 / se 5.9e-11.
Deferred: nothing new (DEFERRED's ps line no longer lists `by=`). Next: `by=` on cc.

## 2026-11-30 (sixty-second slice): `by=` on cs, REML gam and discrete bam (PLAN step 3)

Lifted the parser's and `TermSpec`'s refusals of `by=` on cs; `api` builds it on cr's by branches with `shrink=CS_SHRINK`; `build_python_cr_by_factor_term` now carries `term.shrink`. Section 43 (43a numeric by, 43b factor by; REML gam and discrete bam, with and without select; REML gams also record mgcv's null-pair-swapped refit).
Tests: 977 → 990 (+14 in `tests/test_cs_by.py`; `test_by_on_cs_is_refused` retired under SETTINGS condition 5, replaced by `test_cs_by_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): eta 1.1e-11, se 1.2e-11, edf 3.4e-7 of the gate, predict 1.2e-11 / se 1.2e-11; mgcv's own order shift 5.4e-4 (gate 1e-3).
Deferred: nothing new (DEFERRED's cs line gains the section 43 number). Next: `by=` on ps.

## 2026-11-30 (sixty-first slice): `by=` on ts, REML gam and discrete bam (PLAN step 3)

Merged PR #72 after checking all six SETTINGS conditions (branch delete refused by the proxy). Lifted the parser's refusal of `by=` on ts; `api` builds it on tp's by branches with `shrink=TS_SHRINK` (`factor_by_terms(shrink=)`). No engine change. Section 42 (42a numeric by, 42b factor by; REML gam and discrete bam, with and without select).
Tests: 968 → 977 (+10 in `tests/test_ts_by.py`; `test_by_on_ts_is_refused` retired under SETTINGS condition 5, replaced by `test_ts_by_meets_the_gates`). `make lint` clean. Tier 1 (mgcv 1.9.1): eta 7.0e-11, se 1.4e-10, edf 3.8e-7 of the gate, predict 7.4e-11 / se 1.2e-10.
Deferred: nothing new. Next: `by=` on cs (measure the null-pair order first).

## 2026-11-30 (sixtieth slice): Gamma(link="identity"), REML gam and discrete bam (PLAN step 3, families)

Added `gamma_identity` (gaussian's identity link, Gamma's variance, deviance and `ls`) to `_FAMILY_LINKS`, `_FREE_SCALE_PORTED` and `fit_engine_bam`; the REML P-IRLS `mustart <- y` start now covers it (41a-b also pass without it). Section 41 (41a-b REML, 41c-d discrete, section 37's data). All of R's Gamma links are ported.
Tests: 960 → 968 (+6 in `tests/test_gamma_identity_fit.py`, +1 identity alpha test, +1 `inverse.gaussian` refusal case; the identity refusal cases now use `Gamma(link="sqrt")`). `make lint` clean. Tier 1 (mgcv 1.9.1): REML eta 7.6e-6, se 5.2e-6, edf 2.3e-4 of the gate, sig2 1.2e-7; discrete eta 2.5e-12, se 1.8e-12, Vp 9.3e-12.
Deferred: one line (`validmu` not ported). Next: `by=` on ts.

## 2026-11-30 (fifty-ninth slice): Gamma(link="inverse"), REML gam and discrete bam (PLAN step 3, families)

Merged PR #70 after checking all six SETTINGS conditions (branch delete refused by the proxy). Added `gamma_inverse` (R's default Gamma link) with its link derivatives in `second_deriv_mu_eta`, `third_deriv_mu_eta`, the REML Hessian's `_mu_series` and both `_linkfun`s; discrete bam needed nothing else. The REML gam first failed (P-IRLS started at coef 0, eta 0, mu Inf); it now starts from `mustart <- y` for the inverse link, as gam.fit3 does. Section 40 (40a-b REML, 40c-d discrete, section 37's data).
Tests: 953 → 960 (+6 in `tests/test_gamma_inverse_fit.py`, +1 inverse-link derivative test; the "Gamma" (inverse) refusal cases in `test_unsupported_families_are_refused` and `test_other_gamma_links_and_paths_are_refused_by_name` now use `Gamma(link="identity")`). `make lint` clean. Tier 1 (mgcv 1.9.1): REML eta 3.3e-6, se 7.6e-5, edf 4.2e-3 of the gate, sig2 3.3e-7; discrete eta 7.9e-13, se 1.7e-11, Vp 5.9e-11.
Deferred: one line (`valideta` not ported; the mustart start only for the inverse link). Next: Gamma(identity) or `by=` on ts/cs/ps.

## 2026-11-30 (fifty-eighth slice): quasibinomial/logit, REML gam and discrete bam (PLAN step 3, families)

Added `quasibinomial_logit` (binomial's link, variance, deviance and `mustart`, free scale) to `resolve_family`, `_DEFAULT_LINK` and every binomial name dispatch (variance derivatives, REML Hessian series, initial sp, `bam_fitd`'s `mustart`); lifted `bam_fitd`/`fit_engine_bam`'s refusal for quasibinomial/logit. No algorithm change. Section 39 (39a-b REML, 39c-d discrete; beta-binomial proportions, weights n).
Tests: 947 → 953 (+6 in `tests/test_quasibinomial_fit.py`; the engine refusal test's hand-built family is now quasibinomial/cloglog). `make lint` clean. Tier 1 (mgcv 1.9.1): REML eta 1.5e-4, se 8.0e-4, edf 4.6e-2 of the gate (39b), sig2 3.8e-7; discrete eta 5.4e-13, se 2.4e-12, Vp 1.1e-11, Ve 2.4e-12.
Deferred: one line (quasibinomial: logit only; a response outside [0, 1] not refused by name). Next: Gamma's other links.

## 2026-11-30 (fifty-seventh slice): quasipoisson, REML gam and discrete bam (PLAN step 3, families)

Merged PR #68 after checking all six SETTINGS conditions (branch delete refused by the proxy). Measured quasipoisson's REML gam first: every gate met with no change. Lifted `bam_fitd`'s refusal for quasipoisson/log (non-additive, scale-estimated branch, `mustart <- y + 0.1`); PR #68's nit (Gamma named in `_initial_mu`) done. Section 38 (38a-b REML, 38c-d discrete).
Tests: 942 → 947 (+6 in `tests/test_quasipoisson_fit.py`; `test_discrete_bam_refuses_other_free_scale_families` retired (its only assertion was the quasipoisson refusal), replaced by `test_quasipoisson_fit_meets_the_gates` on 38c-d; the engine refusal test now uses a hand-built quasibinomial). `make lint` clean. Tier 1: REML eta 1.6e-7, se 1.6e-7, edf 1.7e-5 of the gate, sig2 2.7e-9; discrete eta 8.4e-15, se 9.3e-15, Vp 1.4e-14, Ve 2.0e-14.
Deferred: one line (quasipoisson: REML score constant, negative response not refused by name). Next: quasibinomial.

## 2026-11-30 (fifty-sixth slice): Gamma(link="log") in discrete bam (PLAN step 3, families)

Lifted `bam_fitd`/`fit_engine_bam`'s refusal for Gamma/log: `bgam.fitd`'s `scale <= 0`, `additive = FALSE` branch was already the loop `bam_fitd` runs; added `mustart <- y` and the `y <= 0` refusal. Sections 37c, 37d.
Tests: 938 → 942 (+2 `test_discrete_gamma_fit_meets_the_gates`, +2 discrete cases of `test_a_non_positive_response_is_refused_by_name`; the discrete Gamma/log refusal assertion in `test_other_gamma_links_and_paths_are_refused_by_name` replaced by discrete refusals of `inverse`/`identity`). `make lint` clean. Tier 1 (mgcv 1.9.1): eta 2.4e-12, se 1.5e-11, edf 1e-9 of the gate, sig2 2.8e-14, Vp 8.4e-11, Ve 2.5e-11.
Deferred: nothing new (DEFERRED's Gamma line updated). Next: the quasi families.

## 2026-11-30 (fifty-fifth slice): Gamma(link="log") in a REML gam (PLAN step 3, families)

Merged PR #66 after checking all six SETTINGS conditions. Ported `Gamma()` (log link), `fix.family.ls`'s Gamma `ls` (`free_scale_ls`), and its use in the profiled REML (`profiled_scale`: score, gradient and Hessian). Vp now uses the Fisher weights, as gdi1's `rV` does. Section 37 (37a, 37b select).
Tests: 931 → 938 (+7 in `tests/test_gamma_fit.py`, two from the review of `6d0a527`: y <= 0 refused by name; one assertion of `test_the_served_vp_is_the_iterations_own_pp` restated: the REML rebuild now equals bam's PP). `make lint` clean. Tier 1: 37a eta 1.2e-6, se 3.8e-6, sig2 1.1e-8, REML 6.3e-9; 37b eta 7.7e-5, se 6.9e-4, edf 4.6e-2 of the gate. Every cloglog se fell from at most 2.6e-3 to about 1e-10.
Deferred: one line (Gamma: links other than log, discrete bam, 37b's null-space sp ridge). Next: Gamma in discrete bam.

## 2026-11-29 (fifty-fourth slice): gaussian, REML gam and discrete bam (PLAN step 3, families)

Measured first: the REML gam met every gate on gaussian with no change. Ported `bgam.fitd`'s additive, scale-estimated branch and `Sl.fitChol`'s `phi.fixed = FALSE` branch into `bam_fitd` / `_fit_chol`; `EngineGAMFit.scale_override` carries `sig2` to Vp, `vcov` and `summary().scale`. Section 36 (36a-b REML, 36c-d discrete bam).
Tests: 926 → 931 (+7 in `tests/test_gaussian_fit.py`; `test_gaussian_is_refused_by_name` and the gaussian case of `test_unsupported_families_are_refused_by_name` retired, SETTINGS condition 5). `make lint` clean. Tier 1 (mgcv 1.9.1): REML eta 7.1e-6, se 1.0e-4, edf 6.9e-3 of the gate; discrete eta 1.1e-12, se 1.4e-11, predict 1.2e-12, sig2 2e-13, Vp 8.4e-11.
Deferred: one line (gaussian: 36b's null-space sp ridge; summary tests with an estimated scale). Next: Gamma.

## 2026-11-29 (fifty-third slice): `cc` in discrete bam (PLAN step 3, bases)

`hgam.engine.gam_term_build.cc_term_basis` (smoothCon over smooth.construct.cc.smooth.spec on `discrete.mf`'s `mf0`, then Predict.matrix.cyclic.smooth at the binned rows), used by the builder and `fit_term_state`; `_smooth_groups` bins cc. Sections 35d (35b as a discrete bam) and 35e (select=TRUE), recording knots and mgcv's constraint direction.
Tests: 924 → 926 (+2 `test_discrete_cc_meets_the_gates`; the discrete case of `test_cc_refusals_name_what_is_missing` retired; misnamed `test_ps_fit_meets_the_gates` in test_cc_fit.py renamed). `make lint` clean. Tier 1 (local mgcv 1.9.1): knots 4.5e-16, C Z 1.2e-15 (data rows instead: 1.8e-2), eta 2.0e-14, se 4.4e-14, edf 1.2e-6 of the gate, predict 1.4e-14 / 3.7e-14.
Deferred: nothing new (DEFERRED's cc line updated). Next: the families, gaussian first.

## 2026-11-29 (fifty-second slice): `cc`, the cyclic cubic regression spline in a REML gam (PLAN step 3, bases)

Same run: PR #63 (ps in discrete bam) squash-merged after the Ready review of `0d32ba0` (six conditions posted; the branch could not be deleted, the proxy refused the push). Ported `smooth.construct.cc.smooth.spec` (`getBD`, `solve(B, D)`), `place.knots`, `cwrap` and `Predict.matrix.cyclic.smooth` (`hgam.engine.gam_basis_cc`), wired through TermSpec, the builder, predict, parser and api. Section 35 (35a basis, 35b REML, 35c select).
Tests: 920 → 924 (+4 in `tests/test_cc_fit.py`; three refusal-test cases that used `cc` as their unported example now use `ds` / `cp`). `make lint` clean. Tier 1: basis element-wise 4.9e-15 or better (PredictMat wrapped outside the knots 1.4e-15), eta 1.8e-12, se 3.0e-4, edf 4.3e-10 of the gate, predict 1.6e-12 / 1.5e-4.
Deferred: one line (cc refusals: discrete bam, knots, by=, k < 4). Next: cc in discrete bam.

## 2026-11-29 (fifty-first slice): `ps` in discrete bam (PLAN step 3, bases)

`hgam.engine.gam_term_build.ps_term_basis` (smoothCon over smooth.construct.ps.smooth.spec on `discrete.mf`'s `mf0`, then Predict.matrix.pspline.smooth at the binned rows), used by the builder and `fit_term_state`; `discrete_model_frame` bins ps as one group; the api refusal is gone. Section 34d (34b as a discrete bam) and 34e (select=TRUE), recording knots and mgcv's unit constraint direction.
Tests: 918 → 920 (+2 in `tests/test_ps_fit.py`; the discrete case of `test_ps_refusals_name_what_is_missing` retired, replaced by `test_discrete_ps_meets_the_gates`). `make lint` clean. Tier 1: knots 3.1e-15, C Z 4.8e-16 (data rows instead: 1.4e-2), eta 2.8e-8 (gate 1e-3), se 1.2e-11, edf 1.2e-6 of the gate, predict 4.0e-8 / 1.9e-11.
Deferred: nothing new (the DEFERRED ps line now lists discrete bam as ported). Next: `cc`.

## 2026-11-29 (fiftieth slice): `ps`, the P-spline in a REML gam (PLAN step 3, bases)

Same run: PR #61 (cs) squash-merged after the Ready review of `1e25b0e` (six conditions posted; the branch could not be deleted, the proxy refused the push). Ported `smooth.construct.ps.smooth.spec` at m = c(2, 2) and `Predict.matrix.pspline.smooth` (`hgam.engine.gam_basis_ps`), wired through TermSpec, the builder, predict, parser and api. Section 34 (34a basis, 34b REML, 34c select).
Tests: 914 → 918 (+4 in `tests/test_ps_fit.py`; three refusal cases moved from `bs="ps"` to `cc`/`cp`). `make lint` clean. Tier 1: basis element-wise at 3.1e-15 or better (PredictMat outside the knots 9.3e-16), eta 1.1e-12, se 3.0e-4, edf 1.1e-11 of the gate, predict 7.4e-13 / 1.6e-4.
Deferred: one line (ps refusals: discrete bam, knots, m=, by=, mono). Next: ps in discrete bam.

## 2026-11-29 (forty-ninth slice): `cs`, the shrinkage cubic regression spline (PLAN step 3, bases)

Ported `smooth.construct.cs.smooth.spec`: `cs_shrink_penalty` (null eigenvalues 0.1 and 0.01 times the smallest positive one, dsyevr), `cr_basis(shrink=)`, `TermSpec(basis="cr", shrink=0.1)`, parser and api; `gam()` still refuses `bs="cs"` pending Jonathan (the shrunk S depends on the order of two 1e-15 eigenvalues, flipped by a 1e-15 knot change). Section 33 (33a-33e).
Tests: 906 → 915 (+9 in `tests/test_cs_fit.py`, none removed), then 914. `make lint` clean. Tier 1, refusal lifted in tests: eta 1.6e-12, se 3.2e-4, edf 8.2e-7 of the gate, predict 1.4e-12 / 2.7e-4, summary Chi.sq 1.7e-14; with mgcv's pair swapped 33b-d still meet every gate (eta 3.3e-4).
Deferred: one DEFERRED line on the order dependence (33e: the swap moves mgcv's eta 1.6e-3 on a linear truth). Asked Jonathan on the PR (Q1); review of `eee1274`: PLAN.md updated (should fix); Q1 now names the basis gate too. Jonathan chose option (a): refusal removed, `test_cs_is_refused_until_decided` retired (SETTINGS condition 5), replaced by `test_cs_fit_meets_the_gates`; 914 pass.

## 2026-11-29 (forty-eighth slice): `ts`, the shrinkage thin-plate smooth (PLAN step 3, bases)

Ported `smooth.construct.ts.smooth.spec`: `shrink_penalty` sets the tp penalty's two null eigenvalues to 0.1 times its smallest positive one before `scale.penalty`; `TermSpec(basis="tp", shrink=0.1)`; the parser accepts `bs="ts"` (by= refused); summary's `null_space_dim` is 0 for ts. Section 32 (smoothCon, REML gam with and without select, discrete bam).
Tests: 899 → 906 (+8 in `tests/test_ts_fit.py`; the `bs="ts"` case of `test_every_refused_construct_is_refused_by_name` retired, SETTINGS condition 5, replaced by `test_ts_fit_meets_the_gates`). `make lint` clean. Tier 1: basis 6.2e-14 / penalty 3.1e-14 in mgcv's basis, eta 2.8e-12, se 3.2e-4, edf 6.4e-8 of the gate, predict 4.2e-12 / 2.7e-4, summary Chi.sq 3.6e-14, p exact.
Without the shrinkage eta misses by 5.3e-3 (gate 1e-3), so the eta gate holds the port. Nothing deferred. Next: `cs`. Review of `005bf02`: PLAN.md updated (should fix); the REML-gam smooth table nit is a later slice.

## 2026-11-28 (forty-seventh slice): `by=` on tp (PLAN step 3, bases)

Same run: PR #58 (tp in discrete bam) auto-merged after the Ready review of `db26679` (six conditions posted). Ported `by=` on tp: `build_python_tp_term(by=, group=)` (numeric by: no constraint, rows scaled; factor by: constraint on the whole column, one masked copy per level), the parser and `TermSpec` accept it, predict applies it. Section 31: 31a numeric by, 31b factor by, each as REML gam and discrete bam, with and without select.
Tests: 889 → 899 (+10 in `tests/test_tp_by.py`; `test_a_thin_plate_smooth_takes_no_by` replaced by `test_a_thin_plate_smooth_takes_a_by`; the TermSpec tp test's by row now asserts acceptance). `make lint` clean. Tier 1: eta 1.8e-11, se 6.5e-4 (REML; discrete 4e-13), edf 2.1e-6 of the gate, predict 9.7e-12 / 5.2e-4, sp 1.1e-9 (not gated).
Deferred: the REML se line gets section 31's number. Next: `ts`.

## 2026-11-28 (forty-sixth slice): `tp` in discrete bam (PLAN step 3, bases)

`bam(discrete=TRUE)` accepts one-covariate tp: `tp_term_basis` builds the basis on `discrete.mf`'s `mf0` (shift, Xu, column norms, scale.penalty, constraint over its rows) and evaluates `Predict.matrix.tprs.smooth` at the binned rows; the bam refusal is gone. Section 30 (28b, 28c, 28d as discrete bam).
Tests: 883 → 889 (+7 in `tests/test_tp_discrete.py`; `test_the_discrete_bam_path_refuses_a_thin_plate_smooth` retired, SETTINGS condition 5). `make lint` clean. Tier 1: eta 1.7e-8, se 4.6e-12, edf 1.7e-5 of the gate, predict 2.8e-8, shift/Xu 8.7e-16, select summary Chi.sq 4.2e-8, Ref.df exact.
Built on the data rows instead: eta still 1e-12 but shift 7.2e-2 off and sp 1.2e-2 relative. Nothing deferred. Next: `by=` on tp.

## 2026-11-28 (PR #55, Jonathan's decision)

Jonathan chose Q1 option (a) on PR #55: fs fits on a tp base stay refused (mgcv's own fit moves 1.6e-2 under a 1e-12 shift of x on tp, per PR #56's section 29e). Recorded in CONTINUATION, PLAN and DEFERRED. Review nit on `084fb08` done: `fs_basis` refuses knots on a tp base and a k that disagrees with cr's knots.
Tests: 882 → 883 (`test_fs_basis_refuses_arguments_its_base_would_ignore`). `make lint` clean. No key result changed. Next: tp in discrete bam.

## 2026-11-22 (forty-fifth slice): `fs` on its default tp base, engine only (PLAN step 3, bases)

Same run: PR #54 auto-merged after the Ready review of `74f9069` (six conditions posted; branch delete cut by the git proxy). Ported `tp_construct` and `fs_basis(base="tp")`; fits passed against local mgcv 1.9.1 (eta 1.8e-11) but CI's `oracle` (mgcv 1.9.4) failed: X 0.35, eta 2.2e-3 / 3.0e-2. Cause measured: the null pair's rotation is set by rounding and a 0.1 rad rotation moves eta 1.2e-3 (cr and tp). Front-end acceptance reverted; question for Jonathan on PR #55.
Tests: 881 → 882 (`test_fs_tp_basis_matches_smoothcon_up_to_the_null_pair`). `make lint` clean. Tier 1: range columns 2.5e-14, null pair as a subspace 4.5e-15, penalties 6.6e-15. PR #54's nit (`tp_predict`'s counterpart) done.
Deferred: the fs null-pair line. Next: depends on Jonathan's answer; otherwise tp in discrete bam.

## 2026-11-22 (PR #54 review follow-up, `ada3807`)

Should fix 1: tp's `max.knots` subsampling refusal raises `HgamNotImplementedError` (was `HgamValidationError`); engine test updated, `test_tp_max_knots_subsampling_is_refused_through_gam` added. Should fix 2: `tp_basis` and its module name `smooth.construct.tp.smooth.spec` / `construct_tprs`, mgcv 1.9-4; stale polaris-re references removed.
Nit: 28c predicts new data at a nonzero offset (fixture regenerated; eta new 4.7e-12). Tests: 880 → 881. `make lint` clean. No key result changed.

## 2026-11-22 (forty-fourth slice): the one-covariate `tp` basis, measured (PLAN step 3, bases)

No open PR at start (PR #53 merged). Section 28 fixtures: `smoothCon(s(x, bs="tp", k=8))`, `s(x) + s(z, bs="cr")` (binomial cloglog), two tp smooths with an offset (Poisson), and `select=TRUE`. No engine change: the moved `tp_basis` met every gate.
Tests: 876 → 880 (`tests/test_tp_fit.py`). `make lint` clean. Tier 1 (mgcv 1.9-1): basis in mgcv's gauge 6.2e-14 (design) and 3.0e-14 (penalty); eta ≤ 8.2e-12 on data and new data, se ≤ 3.2e-4 relative, edf ≤ 7.9e-9 of the gate; structure and coefficient names exact.
Deferred: se line extended with the tp numbers. Next: `fs` on its default tp base.

## 2026-11-22 (forty-third slice): the `newton` port is the default (PR #48 follow-up (b), second slice)

Jonathan chose PR #51 Q1 option (a) (like-for-like gating; the PRIORITIES text is PR #52, not this slice). `fit_engine_gam(newton_iteration=None)` now runs the port; `"hgam"` stays opt in. `_refuse_t2` no longer refuses `select=TRUE` in a REML gam. `summary()` reports the test the search ran (`EngineGAMFit.conv_tol`; mgcv's gradient relative to `5 * score.scale`).
Tests: 877 → 876 (`test_t2_refusals`' select case removed, replaced by `test_mgcv_newton`'s 27d3 default case, now through public `hgam.gam`). `make lint` clean. Against mgcv's default fits (tier 1): 27b2 eta 8.1e-11, 27d3 2.1e-10 (predict 3.2e-10, se 2.5e-3), by-numeric 1.2e-10, t2 1.96e-10; at conv.tol 1e-12 vs tight refits ≤ 9.6e-11.
Deferred: unchanged (inner P-IRLS conv.tol/100, quasipoisson log-scale coordinate, edge.correct). Next: the bases, `tp` first.

## 2026-11-21 (forty-second slice): mgcv's `newton` port, opt in (PR #48 follow-up (b), first slice)

PR #50 auto-merged (six conditions posted; branch delete cut by the git proxy). Ported `newton` (gam.fit3.r) as `newton_select_lambdas(iteration="mgcv")`, default unchanged; `mgcv_reml_score_offset` and `saturated_log_likelihood` (fix.family.ls) for `score.scale`. The convergence test alone regressed four select fits (paths diverge at the step logic), so the whole iteration is ported.
Tests: 866 → 877 (`tests/test_mgcv_newton.py`; fixture 27e). `make lint` clean. Against mgcv's default fits (tier 1): iteration counts equal on all five; eta 27b2 8.1e-11, 27d3 2.1e-10 (predict 3.2e-10), sz select 6.6e-5, fs select 1.8e-10, by-numeric 1.2e-10; at conv.tol 1e-12 vs tight refits 1.2e-10.
Deferred: quasipoisson `score.scale`, gamma != 1 offset unmeasured, sz select final score 8.8e-4. Question for Jonathan: Q1 (reference for ridge cases). Next: the port as default, refusal lifted.

## 2026-11-21 (PR #49 review nits)

Jonathan asked for PR #49's two nits after it merged. `control={}` (mgcv `control = list()`) returns the default `conv.tol` instead of a misleading validation error; the inner P-IRLS `conv.tol/100` tightening (gam.fit3.r:1308, not ported) is recorded in DEFERRED for follow-up (b).
Tests: 865 → 866 (one case inside `test_default_conv_tol_is_unchanged`; PR #50 review nit: `test_empty_control_on_discrete_bam_is_the_default`). `make lint` clean. No key result changes; no fixture change.
Next: follow-up (b), the `newton` port.

## 2026-11-21 (forty-first slice): `gam.control(newton = list(conv.tol = ))` (PR #48 follow-up (c))

Same run: PR #48 auto-merged after the Ready review of `b232be4` (six conditions posted; branch delete cut by the git proxy). `control={"newton": {"conv.tol": x}}` on `gam(method="REML")` and `hgam.gam`, threaded to `newton_select_lambdas`; default 1e-6; other entries and discrete bam refused; `summary().epsilon_rel` reports the tolerance used.
Tests: 855 → 865. `make lint` clean. At 1e-12 against mgcv's tight refits (tier 1, mgcv 1.9-1): 27b2 eta 4.8e-10, predict 7.7e-10, se 2.6e-3; 27d3 eta 1.2e-9, predict 1.9e-9, se 2.5e-3, edf 1.4e-7 of gate.
Deferred: hgam's Newton stop test is not mgcv's (27d3 reports converged=False at 1e-12 where mgcv converges). Next: follow-up (b), the `newton` port.

## 2026-11-21 (fortieth slice): `select=TRUE` with t2 (fourth step of `t2`, PLAN step 3)

No open PR at start (PR #47 merged). No engine change: `null_space_penalty` gives smoothCon's t2 null-space penalty at modCon 0 and 2 (27d1: 2.3e-14, rank 3). `select=TRUE` with t2 lifted for discrete bam only; a REML gam keeps a narrower refusal (no test removed).
Tests: 849 → 855. `make lint` clean. Section 27d (tier 1, mgcv 1.9-1 local): discrete bam eta 1.4e-11, se 3.5e-11, edf 2.4e-5 of gate, predict 7.2e-12 / se 3.3e-11, |Cp| 5.7e-15; four sp, structure exact.
Question for Jonathan: REML gam `p ~ f + t2(x, z)` with select misses predict by 1.3e-3 against mgcv's tight refit (hgam log sp 5.66; mgcv 4.85 default, 18.8 tight). At conv_tol 1e-12 hgam meets it (1.9e-9). Next: his answer, then `tp`.
PR #48: Jonathan chose (a). Follow-ups (c) `gam.control(newton=list(conv.tol=))` and then (b) the `newton` port are added to PLAN step 3. Next: (c).

## 2026-11-20 (thirty-ninth slice): `t2` on cr in discrete bam (third step of `t2`, PLAN step 3)

No open PR at start (PR #46 merged). bam's `modCon = 2` (t2 fit constraint = `Cp`, built on `mf0`), joint `compress.df` for t2's covariates, `uniquecombs`' multi-column text order with R's `as.character` (`r_double_string`); `tero` skips t2. Retired refusal case: `test_t2_refusals[discrete=True]`, replaced by `test_discrete_t2_meets_the_gates`.
Tests: 838 → 846. `make lint` clean. Section 27c (tier 1, mgcv 1.9-1 local): eta 6.3e-12, se 2.8e-11, edf 4.8e-5 of gate, predict 5.6e-12 / se 3.1e-11, |Cp| 5.9e-15, joint compress.df rows and index exact; structure exact.
Deferred: vcov/summary on a discrete t2 fit (refused, not measured); `r_double_string` above 1e15. Next: `select=TRUE` with t2.
PR #47 review (9820042): fixture 27c5 holds compress.df's joint grid branch (12000 rows, 4603 rows and index exact, values 2.7e-15; fit eta 1.3e-12). Tests 846 → 849.

## 2026-11-20 (thirty-eighth slice): `t2` on cr, the REML fit (second step of `t2`, PLAN step 3)

PR #45 auto-merged in this run (six conditions posted; the branch could not be deleted, the git proxy cuts the push). t2 wired into `gam(method="REML")` in smoothCon's fit parameterisation; `G$P` not ported (spans agree to 1.1e-14), so `vcov`/`summary`/`k_check` refuse t2. Retired refusal-only t2 cases (SETTINGS condition 5): `test_gam_still_refuses_t2`, the `t2()` formula refusal and `TermSpec(basis="t2")` refusal, replaced by `test_t2_meets_the_gates` (the formula cases now refuse `full=`, `ord=` and three margins).
Tests: 823 → 838. `make lint` clean. Section 27b (tier 1, mgcv 1.9-1): eta 2.4e-4 and 4.4e-4 (vs tight refit; 7.6e-4 vs default, reported), se 3.1e-3, edf 3.5e-2 of gate, predict 5.7e-4 / se 3.6e-3, fit at mgcv's sp 8.7e-12; structure exact.
Deferred: `G$P`; the f + t2 flat ridge (mgcv default vs tight 1.2e-3). Next: t2 in discrete bam (joint compression).
PR #46 review (742464d): unconditional se on a t2 fit refused (mgcv does not map `Vc` through `G$P`); nits done (`t2_raw_design` counterpart line, DEFERRED note on `fit.coef`). Tests stay 838.

## 2026-11-20 (thirty-seventh slice): `t2` on cr, the basis (first step of `t2`, PLAN step 3)

No open PR at start (PR #44 merged). Ported `smooth.construct.t2.smooth.spec`, `t2.model.matrix`, `Predict.matrix.t2.smooth`, `nat.param` type 3 and smoothCon's sparse fit constraint plus `Cp` prediction constraint (`hgam.engine.gam_basis_t2`); `gam()` still refuses t2. Section 27 added (two and three cr margins); every existing fixture regenerated unchanged.
Tests: 818 → 823. `make lint` clean. Section 27 (tier 1, mgcv 1.9-1): rank, null.space.dim, p.lab exact; margin P 8.0e-15, raw X 1.8e-14, C and Cp 5.1e-15 (up to column signs: one k = 3 margin column has the opposite sign); X/S 2.3e-14, Xp/Sp 2.5e-14, PredictMat 3.7e-14 (up to an orthogonal map).
Deferred: nothing new. Next: the t2 REML fit (gam.setup's `G$P`, fit to prediction parameterisation).

## 2026-11-20 (thirty-sixth slice): `select=TRUE` with te (fourth step of `te`, PLAN step 3)

PR #43 auto-merged in this run (six conditions posted). `select=TRUE` with te needed no engine change: `null_space_penalty` matches smoothCon's `need.full` third penalty; the refusal and its refusal-only test case are gone (SETTINGS condition 5, replaced by the four 26d fit cases). PR #43 nit: `fit_term_state` now passes only supplied knots to `te_basis`, so default knots come from the build rows in both builders.
Tests: 812 → 818. `make lint` clean. Section 26d (tier 1, mgcv 1.9-1): null-space penalty 1.6e-14, S 3.7e-15, rank [12, 10, 3]; REML gam eta 3.3e-5, se 2.7e-3, edf 9.1e-4 of gate; discrete bam eta 3.6e-13, se 4.7e-13, C Z 1.1e-15; predict within gate; structure, rank, names exact.
Deferred: nothing new. Next: `t2`.

## 2026-11-20 (thirty-fifth slice): `te` on cr in discrete bam (third step of `te`, PLAN step 3)

No open PR at start (PR #42 merged). te in `bam(discrete=TRUE)`: `_tero` keeps `kind` (it turned te into ti), `discrete.mf` margins include te, and `te_basis(frame=)` builds the term on `mf0` (knots, penalty scaling, constraint) with the design by `te_predict_design` at the binned rows. The discrete refusal case in `test_te_refusals` is retired (SETTINGS condition 5), replaced by the 26c cases of `test_te_meets_the_gates`.
Tests: 808 → 812. `make lint` clean. Section 26c (tier 1, mgcv 1.9-1): te(z,x) after tero eta 1.5e-13, se 7.5e-14, edf 6.1e-7 of gate, predict 6.2e-13; f + te(x,z) eta 8.3e-14, se 3.6e-14, edf 3.9e-6, predict 5.6e-14; C Z 1.1e-15 (data rows: 5.1e-2, 2.3e-1); structure, rank, names exact.
Deferred: nothing new. Next: `select=TRUE` with te.

## 2026-11-20 (thirty-fourth slice): `te` on cr, the REML fit (second step of `te`, PLAN step 3)

PR #41 (te basis) auto-merged in this run (six conditions posted). `te(x, z, bs="cr", k=)` parsed (`TensorCall(kind="te")`, bs defaults to cr) and built as `TermSpec(basis="te")` via `build_python_te_term`; predict through the stored `Z`. Refused by name: select=TRUE, discrete bam, a te beside another smooth of its covariates (gam.side not ported), k.check. Refusal-only te cases retired (SETTINGS condition 5), replaced by `tests/test_te_fit.py`.
Tests: 794 → 806, 808 after the review follow-up (k refusals). `make lint` clean. Section 26b (tier 1, mgcv 1.9-1): te(x,z) k=c(5,4) eta 3.0e-4, se 2.0e-3, edf 1.4e-2 of gate, predict eta 2.2e-4, se 1.9e-3; f + te(x,z) eta 4.9e-6, se 2.5e-3, edf 5.0e-4 of gate, predict 8.7e-6, se 2.3e-3; structure, rank, names exact.
Deferred: nothing new. Next: te in discrete bam (26c).

## 2026-11-20 (thirty-third slice): `te` on cr, the basis (first step of `te`, PLAN step 3)

No open PR at start (PR #40 had merged). `hgam.engine.gam_basis_te` ports `smooth.construct.tensor.smooth.spec` (te branch: margins by `smooth.construct`, cr's `noterp` skips the np reparameterisation), `tensor.prod.model.matrix`, `tensor.prod.penalties`, `Predict.matrix.tensor.smooth` and smoothCon's scaling and whole-term constraint, for any number of cr margins. `gam()` still refuses te.
Tests: 789 → 793 (four added), 794 after the review follow-up (constraint_rows test). `make lint` clean. Section 26 (tier 1, mgcv 1.9-1), structure (rank, null.space.dim, columns) exact; te(x,z) X 1.6e-14, S 1.7e-14, PredictMat 1.0e-14, knots 1.6e-15; te(x,z,w) X 1.5e-14, S 1.6e-14, PredictMat 8.5e-15.
Deferred: nothing new. Next: wire te into gam(REML) (section 26b).

## 2026-11-20 (thirty-second slice): `re` beside cr and fs (PLAN step 3)

PR #39 auto-merged in this run (six conditions posted). `s(g, bs="re")` measured, no code change: section 25 holds `s(x, bs="cr") + s(g, bs="re")` and `s(x, f, bs="fs") + s(g, bs="re")` as REML gam and discrete bam (`tests/test_re_fit.py`). PR #39 nits: hgam's fs select fit asserted equal to its no-select fit (exact); the `matrix_rank` vs `eps^0.66` tolerance is a DEFERRED line.
Tests: 785 → 789. `make lint` clean. Section 25 (tier 1, mgcv 1.9-1): REML cr+re eta 1.6e-5, se 4.6e-4; discrete cr+re eta 2.3e-8; REML fs+re eta 6.6e-7, se 7.2e-4; discrete fs+re eta 5.8e-14; edf at most 5.2e-3 of the gate width; predict on new data eta 2.7e-5, se 3.5e-4; structure, rank and names exact.
Deferred: nothing new. Next: `te` on cr.

## 2026-11-20 (thirty-first slice): `select=TRUE` with `fs` (fourth step of `fs`, PLAN step 3)

No open PR at start (PR #38 had merged). smoothCon's `null.space.penalty` branch read: fs takes `need.full`, its three penalties sum to full rank, so mgcv adds nothing; `null_space_penalty` agrees, and the `select` refusal for fs is dropped. The two select refusal cases in `test_fs_refusals` retired (SETTINGS condition 5), replaced by `test_fs_select_meets_the_gates` (section 24e).
Tests: 784 → 785 (three added, two refusal cases removed). `make lint` clean. Section 24e (tier 1, mgcv 1.9-1): REML gam eta 1.1e-4, se 4.3e-4, edf 1.3e-3 of gate; discrete bam eta 6.1e-14, se 3.7e-14; cr + fs eta 2.9e-5, se 4.4e-4, edf 1.6e-2 of gate; structure, rank, names exact; mgcv's fs fit equals its select=FALSE fit (eta difference 0).
Deferred: the fs null-pair sp swap beside s(x) with select (DEFERRED). Next: `re` beside fs and in discrete bam.

## 2026-11-17 (thirtieth slice): `fs` in discrete bam (third step of `fs`, PLAN step 3)

PR #37 auto-merged (six conditions posted; the branch delete was refused by the proxy). `bam(discrete=TRUE)` builds fs on `discrete.mf`'s `mf0`: `fs_basis(frame=)` takes `nat.param` and the penalty scaling over its rows (`fs_frame`, read through `constraint_frame`), and `TermSpec.margin_order` keeps the written order for compression. Refusal test `test_fs_refused_by_bam` retired (SETTINGS condition 5), replaced by `test_fs_discrete_bam_meets_the_gates`.
Tests: 783 → 784. `make lint` clean. Section 24d (tier 1, mgcv 1.9-1), both written orders: eta 6.1e-14, se 3.7e-14, P 1.3e-14, predict 6.3e-14, Ref.df exact, Chi.sq 3e-14; built on the data rows instead, eta misses by 8.1e-3.
Deferred: fs with select=TRUE (refused); the 24c sp nit from PR #37 recorded. Next: select=TRUE with fs.

## 2026-11-17 (twenty-ninth slice): the `fs` fit (second step of `fs`, PLAN step 3)

No open PR at start (PR #36 had merged). `s(x, f, bs="fs", xt="cr", k=)` wired into the REML gam path: parser, `TermSpec(basis="fs")`, `build_python_fs_term`, predict through `Predict.matrix.fs.interaction` with `P` kept in `TermState.fs_p`; no engine change to the fit itself. `test_fs_is_still_refused` retired (SETTINGS condition 5), replaced by `tests/test_fs_fit.py`.
Tests: 769 → 780 (eleven in `tests/test_fs_fit.py`, one parser case; one refusal test removed). `make lint` clean. Section 24b (tier 1, mgcv 1.9-1): eta 1.1e-4, se 4.3e-4 relative, edf 1.3e-3 of the gate width, predict on new data 1.1e-4; structure, names, rank exact.
Deferred: fs in discrete bam, fs with select=TRUE (refused). Next: fs in discrete bam.
Review follow-up (14e18a1): section 24c holds `s(x) + s(x, f, bs="fs")` and `f + s(x, f, bs="fs")` at every gate (eta 9.1e-5, 6.5e-7); k.check NA and null_space_dim 0 tested. Tests 780 → 783.

## 2026-11-17 (twenty-eighth slice): the `fs` basis (first step of `fs`, PLAN step 3)

PR #35 auto-merged (six conditions posted). `nat.param` (type 1) and `smooth.construct.fs.smooth.spec` on cr ported in `hgam.engine.gam_basis_fs`, with `Predict.matrix.fs.interaction`; `gam()` still refuses `bs="fs"`. The full fit would exceed the slice limit, so this is the basis only.
Tests: 767 → 769 (`tests/test_fs_basis.py`, two). `make lint` clean. X, P, S and PredictMat 2.4e-14 relative under one sign-and-null-order column map (section 24, tier 1, mgcv 1.9-1).
Deferred: the null-space order is set by rounding (`dsyevr` needed; mgcv's fit is invariant to the swap, measured 2.8e-14); unused factor levels (PR #35 nit). Next: the fs fit.

## 2026-11-17 (twenty-seventh slice): factor `by` on cr, first widening slice (PLAN step 3)

PR #34 had merged (Jonathan). Section 23 holds `s(x, by=f, bs="cr")` to `smoothCon`'s factor-by branch and to `f + s(x, by=f)` as a REML gam, a discrete bam and a discrete bam with `select=TRUE` plus predict on new data; the existing build already agreed, so no engine change. An ordered categorical is now refused by name.
Tests: 762 → 767 (`tests/test_cr_by_factor.py`, five). `make lint` clean. Basis 1.7e-14; eta 5.7e-7 (gam) and 1.3e-13 (bam); se 5.6e-4 relative; edf diff 2.3e-4 of the gate width; structure, names and rank exact (tier 1, mgcv 1.9-1).
Deferred: ordered factors (DEFERRED line). Next: `fs`.

## 2026-11-17 (twenty-sixth slice): `nthreads` as a BLAS cap (Priorities item 3, PR #31 option A)

PR #33 auto-merged (six conditions posted; the branch delete was refused by the proxy again). `hgam.bam(..., nthreads=1)` maps bam's `nthreads` (read in bam.r 1.9-4: scalar expanded to `rep(n, 2)`, non-finite or < 1 becomes 1) onto `threadpool_limits(n, user_api="blas")` for the length of the fit, through the new extra `hgam[threads]`; without it only `nthreads=1` is accepted; the two-element form is refused.
Tests: 756 → 762 (`tests/test_nthreads.py`, six). `make lint` clean. Exit fit meets its gates at `nthreads=1` and `4` (the two differ by 3.3e-8 in eta). Benchmark: median 0.49 s at the default, 1.98 s at `nthreads=4` (mgcv 0.98 s).
`threadpoolctl` also went into the `dev` extra so CI exercises the cap; that and the extra wait for Jonathan's merge (SETTINGS condition 4).

## 2026-11-17 (twenty-fifth slice): the unseen-level refusal (PR #32 review b087411, should-fix 1)

A factor level the fit did not see is now refused at predict time as not ported (`HgamNotImplementedError`, in `_FactorCoding.encode(at_predict=True)` and the engine's `_codes`), naming mgcv's behaviour (`predict.gam` warns and recodes to NA; `predict.bamd` zeroes the dummies, read in mgcv 1.9-4). The fit-time message for a `Factor` value outside its stated levels no longer claims mgcv refuses it.
Tests: 756 pass before and after, no xfail (assertions added inside existing tests: discrete=False predict and the fit-time `Factor` case). `make lint` clean. No key result changes; no fixture needed for a refusal.
Deferred: unseen-level handling itself (DEFERRED line updated).

## 2026-11-17 (twenty-fourth slice): initial-scope confirmation PR

PR #31 auto-merged (six SETTINGS conditions posted; the branch delete was refused by the proxy). PR #24 has merged, so I followed PLAN.md step 2: a PR that changes only routine files and asks Jonathan to confirm the initial scope, with a checklist of each item, its test, fixture and numbers.
Tests: 756 pass before and after, no xfail. `make lint` is clean. Pinned-image run (CI `oracle`, PR #31 head): 756 pass against the tier 3 fixtures.
The numbers quoted are tier 1 (mgcv 1.9-1). CI does not print the tier 3 margins, and its artifacts are blocked here.
Deferred: nothing new.
Review b087411: should-fix 1, the unseen-level refusal is a mislabelled `HgamValidationError`; it is moved out of the checklist's refusals, and a slice is scheduled in CONTINUATION. Should-fix 2: the exit row was remeasured (eta 7.5e-8, se 7.2e-7, edf 1.4e-6).
At Jonathan's request, CI's `oracle` job now prints the key-result margins (`margin` fixture, `HGAM_REPORT_MARGINS`). This found that eight M4 test modules read the committed tier 1 fixtures, not the oracle's. They now read `conftest.FIXTURES`. Locally: 756 pass; the margin table matches the checklist's (15b eta 2.2e-8, below the 4.0e-5 recorded before the constraint rows).
Pinned image (`oracle` 134048849560): 756 pass with every module on tier 3; margins in the PR #32 checklist. Jonathan confirmed the initial scope (option (a)); the next slice is the unseen-level refusal.

## 2026-11-17 (twenty-third slice, follow-up): Jonathan's answer on PR #31

Jonathan chose option (A) as a setting: `nthreads` (default 1) caps BLAS through `threadpoolctl` inside `bam_fitd`; large data (about 30m rows) is deferred. Recorded in CONTINUATION (next slice) and DEFERRED; the review nit's timing ranges are added to finding 0002. Docs only.
Tests: 756 pass before and after, no xfail. `make lint` is clean.

## 2026-11-17 (twenty-third slice): run time, profile and a question

No open development PR (PR #30 merged). Started Priorities item 3. The profile shows that on four threads OpenBLAS makes X'WX 4.5x slower and the penalty `eigh` 20x slower inside `bam_fitd`. A scoped cap needs a decision (threadpoolctl is "Always ask"), so this PR asks and adds only the README note and a finding addendum. The PR #15 sz nit was already handled.
Tests: 756 pass before and after (docs only), no xfail. `make lint` is clean.
Run time, this machine: default threads median 3.07 s (7 fits), `OPENBLAS_NUM_THREADS=1` 0.57 s; mgcv 0.98 s (finding 0002).
Deferred: nothing new.

## 2026-11-17 (twenty-second slice): gam.check's report

PR #29 (k.check's ti branch) auto-merged (six SETTINGS conditions posted); its branch delete was refused by the proxy. Ported `gam.check` (plots.r) without plots as `GamFit.gam_check(data, seed=)`: `outer.info` grad/hess carried from `bam_fitd`, model rank, `qq.gam`'s ten draws, then k.check; section 22, `tests/test_gam_check_bam.py`. PR #29 nit: tie test at relative 1e-12. Fixed a garbled heading in CONTINUATION from the previous slice.
Tests: 747 pass before; 756 pass, no xfail after (+6 gam.check, +3 tie grids). `make lint` is clean.
Tier 1, mgcv 1.9-1: method/optimizer/rank 132/132 exact; k table k' exact, edf 1.4e-6, k-index 1.3e-10, p exact; grad 1.1e-5, Hessian 6.2e-6 absolute (not key results).
Deferred: plots; R's print formatting of outer.info and printCoefmat's digit rules. M4 is done for the exit fit.

## 2026-11-17 (twenty-first slice): k.check's tensor branch

No open development PR (PR #28 merged). Ported k.check's ti branch (plots.r): `gr.f` finite-difference rescaling through `predict_term_design`, then 3 nearest neighbours via SciPy `cKDTree` in place of `k_nn`; ties at the third neighbour refused. `tests/test_ti_is_not_ported` replaced by `test_ti_tensor_branch` (fixture-backed) plus `test_ti_neighbour_tie_is_refused`.
Tests: 746 pass before; 747 pass, no xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1 (section 21, unchanged): ti(PolYear,AttdAge) k-index 1.3e-10 relative, p-value exact (0.7875; subsample branch 0.88).
Deferred: mgcv's kd-tree tie order (refused). Next: gam.check's printed report.

## 2026-11-17 (twentieth slice): k.check, gam.check's first step

PR #27 (vcov) auto-merged after both reviews (six SETTINGS conditions posted); its branch delete was refused by the proxy (403). Ported `k.check` (plots.r) as `GamFit.k_check(data, seed=)` with `deviance_residuals` (residuals.gam) and `Family.dev_resids`; section 21, `tests/test_k_check_bam.py`.
Tests: 739 pass before; 745 pass, no xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: labels and k' exact, edf 1.4e-6 at most, deviance residuals 1.8e-7, k-index 6.8e-10 relative, p-value exact (R's draws) on s(AttdAge), s(PolYear), s(AttdAge):StudyYear_C; sz NA as mgcv.
Deferred: the ti branch of k.check (PredictMat scaling and the k_nn kd-tree); gam.check's printed report.
Review 7c35e5c should-fix 1: section 21 adds `k.check(b14, subsample = 1000, n.rep = 50)`; the subsample branch gives k-index and p exactly as mgcv on the three 1-D terms. 746 pass.

## 2026-11-17 (nineteenth slice): vcov on the exit fit

Ported `vcov.gam` (mgcv.r): `GamFit.vcov(freq=, dispersion=)` gives Vp, Ve (`Sl.postproc`'s `F %*% Vp`) and the dispersion rescaling; `GamFit.coefficient_names` gives `names(b14$edf)`. Section 20, `tests/test_vcov_bam.py`. PR #26 had merged; PR #24 (Jonathan's planning PR) is open and not a development PR.
Tests: 727 pass before; 737 pass, no xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: Vp diagonal 8.3e-6 relative, Ve diagonal 8.7e-5, dispersion = 2 alike (gate 1%); names exact on 132 coefficients.
Deferred: `unconditional=True` on a discrete fit is refused (mgcv's Vc is Sl.postproc's sp-corrected one, up to 4.07x Vp); the off-diagonal is reported, not gated.
Review 4003b4e: should-fix 1, section 20b adds a gaussian REML fit: names exact, `dispersion = 2` diagonal 3.1e-6 (Vp 3.0e-6); should-fix 2, Vc is up to 4.07x Vp, not 3.1x. 739 pass.

## 2026-11-17 (eighteenth slice): the smooth-term p-value in summary()

PR #25 auto-merged (six SETTINGS conditions checked and posted). `re_test` now returns `reTest`'s p-value, `psum_chisq(stat, ev)` (mgcv.r), and `summary()` of a discrete fit reports it (and prints it). New test in `tests/test_summary_bam.py`; no new fixture (section 16 already holds `s_table[:, 3]`).
Tests: 726 pass before; 727 pass, no xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: p-value 3.2e-7 absolute at most on the eight exit smooths (gate 1e-3 or 1%); five are 0 in both.
Deferred: the estimated-scale p-value (`psum.chisq(0, c(ev, -stat/k), ...)`) stays refused with `sig2 != 1`.
Review 4fb2174 should-fix 1: the text report's footer depends on whether every p-value is filled (it said psum.chisq was not ported); both report tests updated. 727 pass.

## 2026-11-17 (seventeenth slice, review follow-up): PR #25 review b892122

Should-fix 1: three section 19 cases (`aux_lim`, `cfe_fail`, `cfe_clamp`) hold davies.c's auxiliary-loop `lim` exit (p = 2, ifault 0, as mgcv), `cfe`'s fail return and `axl` clamp to mgcv. Nit 1: DEFERRED's liu2 line says chi2 only and lists the remaining unreached branches.
Tests: 718 pass before; 724 pass, no xfail after (+6, the new cases in two parametrised tests). `make lint` is clean. Only `psum_chisq_davies.json` changed on regeneration.
Tier 1, mgcv 1.9-1: the new cases meet the existing assertions (p 1e-8, trace counts exact).
Merged with this run's own fix of the same review: a fourth case, `negative_nc` (davies.c's ifault = 3, p = NA as mgcv). Tests: 726 pass, no xfail.

## 2026-11-17 (seventeenth slice): psum.chisq and Davies' algorithm

Ported mgcv's `davies.c` (`hgam.frontend.davies`: errbd, ctff, truncation, findu, integrate, cfe, davies, with R's `revsort` and `log1pmx`) and `psum.chisq` / `liu2` (mgcv.r) into `smooth_tests`. New fixture section 19 (`psum_chisq_davies`, 15 cases plus liu2), `tests/test_psum_chisq.py`. Not yet wired into `summary()`.
Tests: 678 pass before; 718 pass, no xfail after (+40, all in `tests/test_psum_chisq.py`). `make lint` is clean.
Tier 1, mgcv 1.9-1: p-value 4.4e-16 absolute at most (gate 1e-3 or 1%); davies' trace 4.3e-15 relative, its term, integration and call counts and ifault exact on every case (aux integration, convergence factor, range exits, ties, liu2 fallback).
Deferred: Davies' ifault 2 branch has no fixture; liu2 uses SciPy's ncx2 for pnchisq.

## 2026-11-17 (sixteenth slice): summary.gam's smooth-term table, Chi.sq and Ref.df

PR #22 auto-merged (all six SETTINGS conditions checked and posted). Ported `reTest`, `recov` (no random terms) and `mroot` (mgcv.r) into `hgam.frontend.smooth_tests`; `summary()` of a discrete fit reports Chi.sq and Ref.df for fully penalised smooths; `bam_fitd` now carries X'WX. New fixture section 18 (`mroot_chol`); `tests/test_smooth_tests.py`; smooth-table tests in `tests/test_summary_bam.py`. PR #22's review nit (r_rng docstring) fixed.
Tests: 665 pass before; 678 pass, no xfail after (Jonathan's option (a): sz Ref.df reported, not gated) (review fix: smooths beside a `bs="re"` term keep None, `recov`'s re branch not ported; null.space.dim by mgcv's select/re rule). `make lint` is clean.
Tier 1, mgcv 1.9-1: Chi.sq 1.7e-6 relative on all eight exit smooths; null.space.dim exact; Ref.df exact on five, the three sz terms 7/6/5 vs 11/7/6 (rounding-set rank; p with hgam's eigenvalues 3e-6 from mgcv's): not gated, option (a). mroot 5.8e-15.
Deferred: p-value (`psum.chisq`, Davies), `testStat`, random-effect terms in `recov`, the `gam()` path.

## 2026-11-17 (fifteenth slice): discrete bam's constraint rows

Ported R's RNG (`set.seed`, Mersenne-Twister, `sample.int` Rejection: RNG.c, random.c) and `discrete.mf`'s padded frame `mf0` (bam.r, `discrete_model_frame`); cr and ti-margin constraints in `fit_engine_bam` are `colMeans` over it, as `smoothCon` takes them (ADR 0002). New fixture section 17, `tests/test_discrete_constraint_rows.py`; strict xfail lifted.
Tests: 647 pass and 1 strict xfail before; 665 pass, 0 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: R draws exact; `mf0` 5.7e-14; constraint directions 1.2e-15 (gate 1e-8). Exit fit: intercept 4.8e-7 (was 3.6e-3), eta 7.4e-8 (was 1.1e-4), se 7.0e-7, edf 1.3e-6.
Deferred: an offset beside weights is refused in a discrete fit; 12d and 13a eta moves 1e-9 to 3e-6 with the summation order alone; 12a's ti sp still 1.11 times mgcv's (eta 2e-13).

## 2026-11-16 (fourteenth slice): summary of a discrete fit, the parametric table

Ported `summary.gam`'s parametric table (mgcv.r): `GamSummary.parametric` (Estimate, Std. Error from Vp, z, 2 * pnorm), mgcv's coefficient names (`GamFit.parametric_names`); `summary()` now accepts a `discrete=True` fit. New fixture section 16 (`bam_discrete_exit_summary`), `tests/test_summary_bam.py`.
Tests: 644 pass before; 647 pass and 1 strict xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: contrasts 8.1e-7, se 1.8e-5 relative, edf 2.2e-3, names exact. Intercept 3.6e-3 (gate 1e-3): it is s(AttdAge)'s level, the constraint row set of discrete bam (strict xfail; question on the PR).
Deferred: smooth-term tests (Ref.df, Chi.sq, p: testStat / reTest / psum.chisq) to the next slice; estimated-scale p.table not ported.

## 2026-11-16 (thirteenth slice): predict on new data from a discrete fit

Ported `predict.bamd`'s re-discretisation (bam.r): `GamFit.predict` re-bins new data with `discretise_frame` for a `discrete=True` fit; `discrete=False` predicts at raw covariates. New fixture section 15 (`bam_discrete_exit_predict_a`, `_b`), `tests/test_predict_bam.py`. Also fixed review nit 1 of PR #19 in finding 0002.
Tests: 640 pass before; 644 pass after. `make lint` is clean.
Tier 1, mgcv 1.9-1: 15a (binned) eta 8.4e-5, se 2.3e-4 relative; 15b eta 4.0e-5, se 2.2e-4. Without re-binning 15a missed by 3.4e-3.
Deferred: unseen factor levels refused (mgcv zeros them); `type="terms"` / `"lpmatrix"` not ported.

## 2026-11-16 (twelfth slice): the M3 benchmark of the exit model

Timed the exit model, `hgam.bam` vs `mgcv::bam(discrete = TRUE, select = TRUE)`, median of 15 after a warm-up (`docs/findings/0002-exit-benchmark.md`, scripts in `docs/findings/exit_benchmark/`). No engine change.
Tests: 640 pass before and after. `make lint` is clean.
mgcv 1.9-1 0.98 s; hgam 2.2 to 2.4 s at OpenBLAS's default 4 threads, 0.42 s on one thread. Inside the ten-times rule; nothing tuned.
Deferred: BLAS thread oversubscription on small problems, after M4.

## 2026-11-16 (eleventh slice): hgam.bam / hgam.gam wired; the exit test passes

`hgam.gam` (mgcv.r) and `hgam.bam` (bam.r) forward to the front end (`family=` + `link=`, unported methods refused); the response `a / b` (R's `model.frame`) is parsed and evaluated. `tests/test_exit.py` fits `hgam_formula` as written on section 14's data and knots, held to every gate; strict xfail lifted. New `tests/test_entry_points.py`.
Tests: 628 pass and 1 xfail before; 640 pass and 0 xfail after (review fix: hgam.gam defaults to mgcv's method="GCV.Cp" and refuses it). `make lint` is clean.
Tier 1, mgcv 1.9-1: the exit fit equals section 14's (eta 1.1e-4, se 2.6e-4 relative, edf 2.2e-3, structure exact vs sections 3 and 14). Also fixed PR #17's review nit (sp attribution in DEFERRED and the log).
Deferred: nothing new.

## 2026-11-16 (tenth slice): the exit formula on bam(discrete=TRUE, select=TRUE)

New fixture section 14 (`bam_discrete_exit_formula`: section 3's `b` refitted with response column p = DthCnt / ExposCnt, exact bam, rank and parametric edf beside it) held in `tests/test_bam_discrete_fixtures.py`; no engine change.
Tests: 627 pass and 1 xfail before; 628 pass and 1 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: eta 1.1e-4 (mgcv's own discrete vs exact gap 7.0e-3), se 2.6e-4 relative, per-term edf 2.2e-3 (FaceSize, Smoke, FaceSize:Smoke included), rank 132 of 132. Structure exact.
Deferred: sp of the ti term (6-14%), of s(Smoke,PolYear) (x1.96) and of s(FaceSize,PolYear) (x0.62; attribution corrected after the PR #17 review), not gated.

## 2026-11-16 (ninth slice): bam(discrete=TRUE, select=TRUE) on f + sz and on a numeric by

New fixture section 13 (13a: section 11a's `f + s(x) + s(f, x, sz)`, 13b: section 10's numeric by, both `bam(discrete = TRUE, select = TRUE)`, exact bam beside them) held in `tests/test_bam_discrete_fixtures.py`; no engine change.
Tests: 625 pass and 1 xfail before; 627 pass and 1 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: 13a eta 1.0e-9, se 1.6e-7, edf (factor included) 3.1e-8, rank 20 of 20; 13b eta 4.7e-14, se 1.3e-13, edf 3.2e-7. Structure exact.
Deferred: mgcv's discrete = FALSE reference fits for 12d and 13a warn "algorithm did not converge" (informational only).

## 2026-11-16 (eighth slice): bam(discrete=TRUE) on cr + ti and on sz

Ported the one-covariate-margin subset of `discrete.mf` (bam.r) as `discretise_frame`; `fit_engine_bam` now fits on binned covariates and accepts sz. New fixture section 12 (12a cr + ti, 12b sz, 12c/12d with select=TRUE, 12e numeric by (review), each with mgcv's discrete = FALSE bam beside it), `tests/test_bam_discrete_fixtures.py`.
Tests: 619 pass and 1 xfail before; 625 pass and 1 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1, vs mgcv's discrete bam: 12e eta 1e-13; 12a eta 3.7e-4, se 1.2e-3, edf 7.1e-3; 12b eta 2e-6; 12c eta 3.6e-4, se 1.3e-3, edf 6.6e-3; 12d eta 1.5e-9. Structure exact. Before binning, 12a matched mgcv's exact bam (8e-9) and missed its discrete bam (4.0e-3).
Deferred: 12a ti sp ~10% off (constraints over data rows vs mgcv's padded frame); predict on new data does not re-bin.

## 2026-11-16 (seventh slice): select=TRUE on the factor + sz shapes

New fixture section 11 (8a and 8b with `select=TRUE`) and a test in `tests/test_rank_deficient_sz.py`; no engine change. The null-space penalties identify the shared directions: mgcv's rank equals the coefficient count and hgam pivots nothing.
Tests: 617 pass and 1 xfail before; 619 pass and 1 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: 11a eta 8e-5, se 3.6e-4, per-term edf 8.5e-4; 11b eta 3.0e-4, se 9.2e-4, per-term edf 3.6e-3. Structure exact.
Deferred: 11a's near-linear s(x) sp (log10 7.40 vs 7.83, flat ridge); 11b's mgcv convergence message differs on the JSON round trip.

## 2026-11-16 (sixth slice): numeric by on a cr smooth

Held `s(x, by=z, bs="cr")` to mgcv (`smoothCon`'s numeric-by branch, smooth.r); constant `by` (mgcv keeps the constraint) is now refused. New fixture section 10 (10a smoothCon, 10b fit, 10c fit with select=TRUE), `tests/test_cr_by_numeric.py`.
Tests: 613 pass and 1 xfail before; 617 pass and 1 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: basis X 1.2e-14, S 2.1e-15 relative, C 0 rows, labels and 12 coef exact. 10c: eta 2.9e-5, edf 4e-4, se 2.1e-4. 10b: edf 0.029, se 0.79%, eta at mgcv's sp 1e-13, but eta at estimated sp 1.24e-3 (gate 1e-3): mgcv's Newton stops short of its own optimum (hgam is 1.9e-4 from mgcv at conv.tol 1e-12).
Jonathan chose option B: 10b now records mgcv at newton conv.tol 1e-12 (REML 2441.46465 vs default 2441.46481) and eta is gated against it, 1.9e-4 (se 9.7e-4, edf 3.5e-3).

## 2026-11-16 (fifth slice): select=TRUE with sz smooths

Accepted `select=TRUE` with sz (smoothCon's `null.space.penalty` need.full branch, smooth.r); the engine's `null_space_penalty` already built it, so only the front-end refusal went. New fixture section 9 (9a smoothCon S with null.space.penalty, 9b section 7's fit with select=TRUE).
Tests: 610 pass and 1 xfail before; 613 pass and 1 xfail after (the refusal test is replaced by an acceptance test). `make lint` is clean.
Tier 1, mgcv 1.9-1: sz null-space penalty 1.1e-14 / 5.7e-14 relative, ranks exact; fit: 6 sp and 18 coef exact, eta 9.2e-5, edf 1.5e-3, se 3.8e-4 relative.
Deferred: the near-linear s(x) penalty's sp (log10 7.29 vs 8.16, flat ridge).

## 2026-11-16 (fourth slice): a factor main effect beside sz smooths

New fixture section 8 (8a: `f + s(x) + s(f, x, sz)`; 8b: `f` with two sz smooths of a two-level factor) and `tests/test_rank_deficient_sz.py`; no engine change.
Tests: 608 pass and 1 xfail before; 610 pass and 1 xfail after. `make lint` is clean.
Tier 1, mgcv 1.9-1: eta 1.0e-4 / 3.6e-5, se 5.8e-4 / 3.7e-4 relative; edf of the involved terms summed 2.1e-3 / 1.2e-3; uninvolved terms inside the gate.
Not met: the per-term split inside the involved terms. mgcv's `gdiPK` choice depends on an arbitrary eigenvector basis (39 of 200 rotations change it): question for Jonathan, DEFERRED.

## 2026-11-16 (third slice): the sz basis

Accepted `s(f, x, bs="sz", k=, xt=list(bs="cr"))` in the front end (mgcv `smooth.construct.sz.smooth.spec` + `smoothCon`'s `XZKr`), knots shared as for cr; other xt, x-first order, `by=` and `select=TRUE` with sz are refused. New fixture section 7.
Tests: 596 pass and 1 xfail before; 608 pass and 1 xfail after (one refusal case in `test_formula.py` now names the still-refused no-xt form). `make lint` is clean.
sz basis vs `smoothCon` (2 and 3 levels): X 1.5e-14, S 1.6e-15 relative, ranks and bs.dim exact. sz fit (tier 1, mgcv 1.9-1): eta 1.0e-4, edf 2.1e-3, se 5.8e-4 relative; default knots would miss eta (1.7e-2).
Deferred: sp differences (log10 units; corrected after review); `f + sz` and two-sz-per-factor rank deficiency (per-term edf split differs from mgcv, next slice); the -2 lower bound on log10 lambda.

## 2026-11-16 (second slice): user-supplied cr knots

Added `knots=` to `hgam.frontend.gam` (mgcv `smooth.construct.cr.smooth.spec`): shared by a variable's cr smooths and ti margins, count must equal k, refused for tp/re and for unused names. New fixture section 6; section 2 now records `labels` (PR #5 nits).
Tests: 586 pass and 1 xfail before; 596 pass and 1 xfail after (incl. review follow-up: by-form knot tests). `make lint` is clean.
cr basis at supplied knots vs `smoothCon`: 1e-14 relative. Knots fit (tier 1): eta 3.3e-5, edf 2.8e-4, se 2.4e-4 relative; the same fit with default knots misses the eta gate (7.6e-3), so the knots are used.
Corrected PR #5's sp claim: 7e-5 on the Poisson fixture, not 1e-7.

## 2026-11-16: M1, outer REML search held to mgcv

Measured the moved Newton REML search against two `gam(method="REML")` fixtures (new: cr + ti binomial-cloglog with weights, section 5; existing: Poisson offset, section 2) instead of porting `newton`: it meets every gate, so it stays ("reuse before porting").
Tests: 583 pass and 1 xfail before; 586 pass and 1 xfail after. `make lint` is clean.
Largest differences (tier 1, mgcv 1.9-1): eta 5.7e-10 / 9.6e-7, edf 1.1e-8 / 2.9e-5, se 8.6e-4 / 5.9e-6 relative; sp agree to 1e-7.
Deferred: the REML score's normalising constant (not a key result) and the 8.6e-4 se difference (inside its gate).

## 2026-11-15: M0, move the engine

Moved 28 engine and front-end modules (about 10,800 lines) from polaris-re into `hgam.engine` and `hgam.frontend`, with no `polaris_re` imports left; dropped polars for NumPy columns; added mgcv counterpart lines to the six ported functions.
Tests: 5 pass and 1 xfail before; 564 pass and 1 xfail after. `make lint` is clean.
No key result was measured: this slice adds no fixture. 43 harness-bound tests stayed behind (`docs/DEFERRED.md`).
The tier-3 fixture artifact could not be downloaded: the network policy blocks its host.
After review: unported refusals raise `HgamNotImplementedError`; the six ports gained tier 1 fixtures (`tero`, `compress.df`, `initial.sp`, `Sl.fitChol`, `bgam.fitd` x2), all inside their gates (eta within 3e-9, edf within 3e-7). 583 pass.

## 2026-11-15: routines and handoff

Added the daily-development and review routines and their settings file, split the engine move into three
steps, and recorded in ADR 0001 that the project is the maintainer's own, with no employer sign-off pending.

## 2026-11-14: scaffold

Created the repository skeleton: package stub, GPL-2.0 licence text, CI, the fixture generator and
three tier 1 fixtures, the exit test as a strict xfail, scope, plan and ADR 0001.
Recorded the mgcv-rust check under `docs/findings/`.
