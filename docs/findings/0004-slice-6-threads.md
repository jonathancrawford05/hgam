# 0004: Slice 6 (threads), design note

Status: built in 0.6 slice 3 (2026-12-31); "As built" at the end says what came out differently. The design note below is
as written on 2026-12-11 (Jonathan's request on PR #105). The gate change it drafts is Jonathan's decision and is not
applied.

## Why slice 6 cannot move today's gate

`docs/PRIORITIES.md` gates `hgam.bam(..., nthreads=1)` against `mgcv::bam(nthreads = 1)`, both with single-threaded
BLAS and OpenMP. At one thread a thread pool changes nothing. Slice 6 is worth doing only alongside a multi-thread rung,
or for users, outside the gate.

## What mgcv threads in the discrete fit (mgcv 1.9-4, read from source)

- `bgam.fitd` (bam.r) passes `npt[1]` threads to `XWXd` only. `Xbd` and `XWyd` take no thread count in the fit.
- `XWXd0` / `XWXd1` (discrete.c) list every term-pair **sub-block** of X'WX (tensor margins give several per pair), sort
  them by estimated cost (`revsort`), and run `#pragma omp parallel for ... schedule(dynamic)` over them. Each block is
  computed by one thread into its own place, with per-thread workspace. So the result does not depend on the thread
  count.
- `diagXVXt` (predict's standard errors, not the fit) splits the columns of V across threads.

## The loops hgam would split

| hgam loop | mgcv counterpart | split | identical to one thread? |
|---|---|---|---|
| `discrete_ops.xwxd` with the `[fast]` kernel (`_xwx_ij_kernel` per sub-block) | `XWXd0` / `XWXd1` over sub-blocks | a thread pool over the sub-blocks, cost-sorted, as mgcv does; the Numba loops already release the GIL (`nogil=True`) | yes, bit for bit: each block's arithmetic is unchanged |
| `CompactDesign.cross_products`, chunked dense path (no kernel) | none (hgam's substitution) | already BLAS-threaded through `nthreads` (threadpoolctl) | no: BLAS's summation order changes with threads |
| `xbd` / `tensor_xb` | `Xbd` (single-threaded in mgcv's fit) | not split | n/a |
| `CompactDesign.diag_xvx` (predict) | `diagXVXt`, V's columns | blocks of rows, each row's `rowSums((X_b V) * X_b)` by one thread | yes, bit for bit |

**Recommendation: a thread pool over independent units, not Numba `prange`.** `prange` inside an accumulation loop
splits the sum over rows, so the order of additions changes with the thread count. That is still within 1e-12, but it
is not identical. A pool over sub-blocks (X'WX) or row blocks (diag) keeps every number identical to one thread. This
is also mgcv's structure. It reuses `benchmarks/xwx_kernel.py`'s `ThreadPoolExecutor` prototype, which produced the
4-thread numbers below. `nthreads` then drives both the BLAS cap and the pool size. Without `[fast]` the pool brings
little: the NumPy `xwxd` was 2.7 to 3.1 times slower than chunked. Users who want threads install `hgam[fast]`, and
without it `nthreads > 1` keeps today's behaviour (BLAS threads only).

**Identity check.** For k in {2, 4}, on the exit fit and on the synthetic frame at 10^5 (both frames), X'WX, X'Wz,
coefficients, eta, edf and Vp at `nthreads=k` are compared with `nthreads=1`. The test asserts
`np.testing.assert_allclose(rtol=1e-12, atol=0)`, as PLAN asks. The design predicts exact equality, so the test also
reports whether the arrays are `np.array_equal`. With `[fast]` absent, the test is skipped, as the kernel tests are.

## Expected scaling (finding 0003, "a compiled `XWXd` kernel, measured"; one X'WX + X'Wz, tier 1)

| frame | n | chunked, 1 thread | chunked, 4 BLAS threads | kernel, 1 thread | kernel, 4 threads |
|---|---|---|---|---|---|
| synthetic | 10^6 | 1.62 s | 1.11 s | 1.25 to 1.39 s | 0.45 s |
| synthetic | 10^7 | 16.9 s | 10.7 s | 13.4 s | 6.2 s |
| integer | 10^7 | 16.2 s | 10.4 s | 6.7 s | 2.25 s |

On 4 threads the kernel gains 2.2 to 3.0x over its own one-thread time, while chunked gains 1.5 to 1.8x. At 10^7 on the
synthetic frame, X'WX was 605 s of a profiled 1030 s fit (finding 0003). Projected at tier 1: about 480 s with the
kernel on one thread and about 220 s on 4 threads. The rest of the fit (about 425 s profiled: X beta 145 s, factor
encoding 34 s, and so on) is not threaded by mgcv either. Of that, X beta is hgam's single-thread excess over mgcv
(145 s against 56 s) and is worth porting on its own, whatever the gate.

What a multi-thread rung would need measured, not projected: mgcv's own `XWXd` at `nthreads = 4` on the runner. Its
blocks scale too, and on the runner mgcv's one-thread `XWXd` is already 2.6x faster than here.

## Draft PRIORITIES wording (for Jonathan; not applied)

In "Run time and memory on large data", replace the wall-time row with two rows:

| Quantity | Gate |
|---|---|
| Wall time of `hgam.bam(..., discrete=True, nthreads=1)` | no slower than `mgcv::bam(discrete = TRUE, nthreads = 1)` on the same frame, both with single-threaded BLAS and OpenMP, at every rung of the ladder up to 30 million rows **[or: up to the largest rung named in DEFERRED]** |
| Wall time of `hgam.bam(..., discrete=True, nthreads=k)` with the extra `fast`, k = 4 (the runner's vCPU count) | no slower than `mgcv::bam(discrete = TRUE, nthreads = k)` on the same frame, BLAS and OpenMP each limited to k threads on both sides, at every rung of the ladder up to 30 million rows |

Added sentence: "Both sides' thread counts are set the same way: `nthreads` in the call, and `OPENBLAS_NUM_THREADS`
and `OMP_NUM_THREADS` equal to k. mgcv threads its `XWXd` sub-blocks, and hgam with `[fast]` threads the same
sub-blocks."

`bench.yml` would gain a `threads` input that sets all three on both jobs.

## As built (0.6 slice 3, 2026-12-31)

- **X'WX with `[fast]`**: `discrete_ops.xwxd` gives the term pairs to a pool of threads, costliest first by mgcv's own
  `Cost` (`XWXd0`). A unit is a term pair, not a sub-block, since the compiled loops form a pair's sub-blocks in one pass.
- **X'WX without `[fast]`**: the design note expected BLAS threads only. Instead the blocks of rows, whose size never
  depended on the thread count, are formed on the pool with BLAS at one thread and added in their order. So the default
  install gains too, and its result no longer depends on the number of threads.
- **X'WX on the dense route** (a model with a term the compact design does not port, such as `s(x)` with its default
  `tp`): its blocks of 65,536 rows run on the pool too. The gain is small, since that route is limited to designs under
  256 MiB: 3.0 s against 3.6 s on 3 x 10^5 rows with three `tp` smooths.
- **`diag_xvx`** (predict's standard errors): blocks of rows on the pool, through `GamFit.predict(..., n_threads=)`, the
  name `predict.bam` uses.
- **BLAS is held at one thread whatever `nthreads` is.** Until 0.5 `nthreads=k` meant k BLAS threads. mgcv's help for
  `bam` advises against threads on both levels, and BLAS's sums change with its thread count.

**Identity.** Every number is the one-thread fit's bit for bit (coefficients, eta, smoothing parameters, Vp, per-term
edf, predict's eta and se), at 2 and 4 threads, on both frames, with and without `[fast]`:
`tests/test_nthreads.py`, and every run in the table below.

**Time** (synthetic frame unless stated, 10^6 rows, tier 1: 4 cores, nothing else running, BLAS on one thread; seconds of
each of two fits):

| path | 1 thread | 2 threads | 4 threads |
|---|---|---|---|
| default install | 74.9, 73.8 | 55.1, 55.2 | 43.7, 43.7 |
| `[fast]`, `kernel_all_rows=True` | 62.7, 62.8 | 40.6, 41.9 | 28.6, 29.6 |
| default install, whole years | 11.6, 11.5 | 10.1, 9.9 | 9.7, 8.7 |
| `[fast]`, whole years | 8.7, 8.7 | 7.7, 7.2 | 6.5, 6.5 |

So four threads take 59% of the one-thread time on the default install and 46% with the compiled loops on every row.
On whole years, where the row reduction leaves little X'WX to do, the gain is about a fifth to a quarter. What is not
threaded (X beta, encoding, binning, the deviance) sets the limit; mgcv does not thread X beta either.

At 0.6.0, with slice 5's faster X beta (tier 1, same machine type, two fits each): the default install takes 68.5 and
68.8 s on one thread and 40.1 and 39.8 s on four (58%), and `[fast]` with `kernel_all_rows=True` 59.5 and 59.9 s and 25.0
and 25.2 s (42%). These are the README's figures.

**Memory.** The default fit at 3 x 10^7 on four threads peaks at 6590 MB at tier 1 (with slice 5's X beta change), against
6538 MB on one thread (without it).
