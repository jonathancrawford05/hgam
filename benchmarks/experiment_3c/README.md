# Experiment 3c: `bam_fitd` on the compact design (not merged)

This branch archives 0.2 slice 3c as it was tried on 2026-12-02 and recorded in `docs/findings/0003-large-frame.md`
("Slice 3c attempt") and PR #89. It is a record, not a candidate for merging. Jonathan decided the way forward on
PR #89: option (d), chunked dense X'WX by default and compact `xwxd` / `xwyd` where the share of unique index pairs
is small.

The code was discarded at the time and rebuilt here on 2026-12-03 from the same edits, on top of `089f022` (`main`
after PR #88). Each variant is one commit, so `git diff` between them shows exactly what changed:

| Commit | Variant | What it does |
|---|---|---|
| `53cbea2` | 1, the switch | `fit_engine_bam` builds `compact_design` (dense path kept for terms it refuses; pivoted-out columns as `drop`) and `bam_fitd(compact=)` forms `X beta`, `X'WX` and `X'Wz` with `xbd`, `xwxd`, `xwyd`. `xwxd`'s sparse accumulation is a SciPy COO -> CSR per sub-block, as merged in #88. |
| `62ebc10` | 2, cached structure | `_xwx_ij` builds each index-column pair's unique-pair structure once per design (`np.unique`, CSR order) and each tensor term's lead columns once per call; sums by `bincount` + `reduceat`. |
| `6a8ed73` | 3, hybrid | as variant 2, but a pair with more than 0.25 n unique index pairs is formed as `(Xi[Ki] * w)' Xj[Kj]` by BLAS. |

## Numbers

One fit of the exit formula on `benchmarks/large_frame.py`'s frame, tier 1 (local R 4.3.3, mgcv 1.9.1 for the
fixtures), 4 vCPU, `OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1`, `time_one_fit.py`:

| n | dense | variant 1 | variant 2 | variant 3 |
|---|---|---|---|---|
| 10^5, 2026-12-02 | 8.4 s (median of 3) to 9.8 s; peak RSS 482 MB against 492 MB for variant 1 | 25.5 s (median of 3) | 15.2 s (median of 3) | 21.9 s |
| 10^5, rebuilt 2026-12-03 | 7.9 s | 29.5 s | 17.2 s | 19.6 s |
| 10^6, 2026-12-02 | 90.9 s | — | 258.5 s | — |

The rebuilt variants reproduce the recorded ordering within run-to-run noise. eta, compact against dense: 2.2e-9
relative at 4000 rows (`test_the_fit_on_the_compact_design_is_the_dense_fit`), 5.2e-8 absolute at 10^6.

Correctness: with variant 1, `make test` gave 1094 passed (`margins_variant1.md` against `margins_main_089f022.md`,
both `HGAM_REPORT_MARGINS=1` reports): every margin inside its gate, 14 of 415 rose at rounding level (largest
relative change Gamma-identity Vp 9.3e-12 to 5.4e-11; exit eta 7.5e-8 to 9.2e-8 absolute, gate 1e-3), 34 fell.
Variant 3, rebuilt: 1094 passed.

Cause (`pair_share.py`): the two 1000-row final marginals (AttdAge, PolYear) give 0.950 n unique index pairs at
10^5 and 0.629 n at 10^6, so `Wbar` is barely smaller than the data. NumPy then makes a separate pass over
n-length arrays for each of about 80 term pairs' sub-blocks, where mgcv's C fuses them in one loop; the dense
path is one BLAS product. At most 10^6 pairs exist, so at 3 x 10^7 rows the share is at most 0.033.
`profile_fit.py` gave the profile behind variants 2 and 3.

## Scripts

Run from the repository root with this branch checked out:

- `time_one_fit.py N MODE ETA_OUT`: one timed fit, `MODE` `dense` or `compact`.
- `pair_share.py`: unique index pairs per data row at 10^5 and 10^6.
- `profile_fit.py`: `cProfile` of one fit at 10^5.

Note what the later work found missing here: even with the products moved off the dense design, `fit_engine_bam`
still builds the n x p design (`assemble_model_design`) for the rank pivot (`pivot_design`, `_warn_if_rank_deficient`),
`_per_term_edf` and the stored `EngineGAMFit.design`, so none of these variants lowers peak memory.
