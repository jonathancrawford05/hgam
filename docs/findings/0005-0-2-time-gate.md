# 0005: The 0.2 time gate: wording and a measurement robust to runner variance

Status: proposal for Jonathan (PR #105, 2026-12-11). Section 2's gates were approved and applied then; the one-job
pairing of section 1 is built since 2026-12-31 (0.6 slice 1): `benchmarks/pairs.py`, which `bench.yml` calls.

Jonathan's decisions for 0.2:
- No slice 6.
- On one thread, hgam's default path is within 2.5x of mgcv on the synthetic frame at every rung both can fit,
  and no slower than mgcv on whole-year data.
- `[fast]` is opt-in, not gated on speed, and held to every key-result gate.
- Memory is 8192 MB or less at 3 x 10^7 rows under the default configuration.

## 1. Runner variance, and how to remove it from the gate

mgcv's 10^7 fit on the synthetic frame, same image and frame, three dispatches: 341 s (2026-12-10), 716 s and 498 s
(2026-12-11). Within each dispatch the median of three fits is tight (spread under 4%). The variance is between
runners, not between fits. Today's `bench` runs mgcv and hgam as separate jobs, so the two sides of a ratio come from
different machines.

**Recommended: one job, one machine, interleaved pairs.** A single `bench` job on `ubuntu-latest`:
- It runs mgcv through the pinned image (`docker run <image@sha256> Rscript benchmarks/large_frame.R N FILE 1`) and
  hgam natively (`uv run python benchmarks/large_frame.py --n N --repeats 1`).
- It alternates the two: mgcv, hgam, mgcv, hgam, mgcv, hgam. Each process does its own warm-up fit and one timed
  fit.
- `compare.py` takes the per-pair ratio hgam / mgcv and gates on the median of the three ratios. Key results are
  gated on every pair (they are deterministic, so one pair suffices in practice).
- Peak memory is each process's own (`ru_maxrss` / `VmHWM`), as now. The two never run at once.

Interleaving cancels slow drift (thermal, a noisy neighbour) as well as the machine difference.

Budget at 10^7: about 3 x (warm-up + fit) on each side is roughly 3 x (2 x 500 + 2 x 660) s, about 2 h, inside
the 6-hour job limit. At 3 x 10^7, mgcv cannot fit on the runner (killed at 2 h 07 m), so that rung stays hgam
alone, as the stop rule says. 10^5 and 10^6 take minutes.

**Fallback, if one job is not wanted:** keep the two jobs, dispatch each rung three times, and gate on the median of
the three per-dispatch ratios. It is simpler to run, but each ratio still mixes two machines, so it needs more
repeats for the same confidence. With the spread seen (341 to 716 s), three dispatches may not be enough.

## 2. Draft PRIORITIES wording ("Run time and memory on large data")

| Quantity | Gate |
|---|---|
| Wall time of `hgam.bam(..., discrete=True, nthreads=1)`, default install (no `[fast]`), synthetic frame | at most 2.5 times `mgcv::bam(discrete = TRUE, nthreads = 1)` on the same frame, at every rung of the ladder both can fit, up to 30 million rows |
| Wall time, same call, whole-year frame (`large_frame.py --whole-years`) | no slower than mgcv on the same frame, at every rung of the ladder both can fit |
| Peak resident memory of the hgam fit at 30 million rows, default configuration | 8 GB or less |
| `[fast]` and `kernel_all_rows=True` | not gated on time or memory; every key-result gate holds (CI's `test-fast` job) |
| Key results at every rung | the gates above, against mgcv's fit of the same frame |

Added text: "Both sides run single-threaded BLAS and OpenMP. Time is judged on the median of three interleaved
hgam / mgcv pairs, run in one job on one runner (finding 0005). A rung mgcv cannot fit on the runner is measured
for hgam alone."

What it needs besides the wording:
- `compare.py`: the time row's threshold becomes 2.5 for the synthetic frame and 1.0 for whole years. It reads
  which frame from the JSON (`large_frame.py` would record `whole_years`), and takes the median of per-pair ratios.
- `bench.yml`: a `whole_years` input, and the one-job pairing above.
- These are gate changes, so they wait for Jonathan's approval of the wording.

## 3. DEFERRED re-read against 2.5x

| line | what it says | under the 0.2 gate |
|---|---|---|
| OpenBLAS default threads on the exit model (2.3x slower) | multi-thread BLAS, outside the one-thread gate | unchanged; stays |
| Run time on large data (PR #31) | rewritten in this PR: 0.2 addressed it; 10^7 default path at 1.32 is inside 2.5x | stays as the record of what is left (X'WX by dense rows, X beta) |
| Time on small frames (ILEC aggregated 57,104 cells: 1.33x native Mac, 2.1x VM; 99,711 rows: 0.83x Mac, 1.06x VM) | real data, below the ladder | Whole-year data, so the "no slower" line would apply if the gate covered sizes below the ladder. Proposed: it covers ladder rungs only (10^5 and up) of the whole-year benchmark frame, so this line stays in DEFERRED, outside the gate. |
