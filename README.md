# hgam

Hierarchical generalized additive models in Python: a GPL port of the hierarchical-GAM core of R's
[mgcv](https://cran.r-project.org/package=mgcv), tested against mgcv itself.

**Status: alpha.** `hgam.bam` fits with `method="fREML", discrete=True` only, and `hgam.gam` with
`method="REML"` only (it must be written out; mgcv's default `GCV.Cp` is refused). Every other method, term,
family or option is refused by name with `NotImplementedError`. The exit test, the target model fitted through
`hgam.bam`, meets every gate against mgcv. What is still to come is in [docs/PLAN.md](https://github.com/jonathancrawford05/hgam/blob/main/docs/PLAN.md).

## Install

```bash
pip install hgam
```

Python 3.12 or later; the only dependencies are NumPy and SciPy. `pip install "hgam[threads]"` adds threadpoolctl
for `hgam.bam(..., nthreads=)` and `predict(..., n_threads=)`, and `pip install "hgam[fast]"` adds Numba (see
"Run time" below). Changes between releases are in [CHANGELOG.md](https://github.com/jonathancrawford05/hgam/blob/main/CHANGELOG.md).

## Usage

Formulas are written as in mgcv, as a string. `data` maps each column name to a 1-D array; string columns are
factors. The frame below is synthetic and built from integer arithmetic, so R builds the same one exactly
(`oracle/make_fixtures.R`, section 50): a shared smooth of `x` plus a group-level deviation for each level of `g`.

```python
import numpy as np
import hgam

i = np.arange(600)
u = (i * i + 3 * i + 7) * 2654435761 % 2**32 / 2**32
data = {"x": (i * 37 % 600) / 60, "g": np.array(["a", "b", "c"])[i % 3]}
data["y"] = np.sin(data["x"]) + np.array([0.0, 0.4, -0.3])[i % 3] * np.cos(data["x"]) + (u - 0.5)

formula = 'y ~ s(x, bs="cr", k=10) + s(g, x, bs="sz", k=10, xt=list(bs="cr"))'
fit = hgam.gam(formula, data, method="REML")  # mgcv: gam(..., method = "REML")
print(fit.smooth_labels, fit.coef.size)
print({term: round(edf, 2) for term, edf in fit.edf_per_term.items()})
```

```text
('s(x)', 's(g,x)') 30
{'s(x)': 8.75, 's(g,x)': 10.83}
```

`predict` takes new data in the same form and returns the linear predictor, with standard errors on request:

```python
new = {"x": np.array([1.0, 5.0, 9.0]), "g": np.array(["a", "b", "c"])}
eta, se = fit.predict(new, se_fit=True)
print(np.round(eta, 3), np.round(se, 3))
```

```text
[ 0.887 -0.858  0.63 ] [0.049 0.049 0.058]
```

`hgam.bam` is mgcv's `bam(method = "fREML", discrete = TRUE)`, for large data. The arguments must be written out,
because `bam`'s default `discrete = FALSE` is not ported:

```python
big = hgam.bam(formula, data, method="fREML", discrete=True)
print(np.round(big.predict(new), 3))
```

```text
[ 0.887 -0.858  0.63 ]
```

`fit.summary()` and `fit.vcov()` follow mgcv's `summary.gam` and `vcov.gam`, and `big.gam_check(data, seed=...)`
follows `gam.check` on a discrete `bam` fit, with the limits their docstrings state. The code above is run by
`tests/test_readme.py`, which checks the printed output and holds both fits to mgcv's on the same frame.

### Shrinkage smooths: `ts` rather than `cs`

Both shrink a term towards zero. Prefer `bs="ts"` where you need the same numbers from hgam and mgcv, or from two
machines. mgcv's `cs` penalises the constant and the linear direction by different amounts, and rounding decides
which gets which, so mgcv itself can return either of two fits for the same data. hgam follows mgcv's
construction, and has the same choice. `ts` treats both alike. `bs="cr"` with `select=True` is also free of it.

## Run time

Time for the same large fit as a share of mgcv 1.9.4's `bam(discrete = TRUE)`, with the math library on one thread on
both sides, on GitHub's 4-core machines and a made-up frame. Below 1, hgam is faster:

| rows | one thread, default install | four threads, `hgam[fast]` with `kernel_all_rows=True` |
|---|---|---|
| 100,000 | 0.68 | |
| 1 million | 0.75 | 0.73 |
| 10 million | 1.23 | 0.66 |
| 10 million, whole-year ages and policy years | 0.16 | |

The runs are in
[docs/findings/0003-large-frame.md](https://github.com/jonathancrawford05/hgam/blob/main/docs/findings/0003-large-frame.md).

On the exit model, a small fit, `hgam.bam` is faster than mgcv's `bam` when OpenBLAS runs on one thread and slower on its
default of one thread per core, because the products inside the fit are small
([docs/findings/0002-exit-benchmark.md](https://github.com/jonathancrawford05/hgam/blob/main/docs/findings/0002-exit-benchmark.md)). With the optional extra
`hgam[threads]` (threadpoolctl), `hgam.bam` caps BLAS at one thread for the length of the fit. The cap is process-wide while the fit runs. Without the extra, BLAS keeps its own thread
count; set the variable before Python starts:

```bash
OPENBLAS_NUM_THREADS=1 python your_script.py
```

### Threads

`hgam.bam(..., nthreads=4)` forms the weighted cross products, the main cost of a large fit, on four threads. It
needs `hgam[threads]` and works with or without `hgam[fast]`. The fit is the same to the last bit whatever
the number of threads. `fit.predict(..., se_fit=True, n_threads=4)` does the same for standard errors on new data.
On the made-up benchmark frame of a million rows, on a 4-core machine, four threads took 40 s against 69 s for one,
and with `hgam[fast]` and `kernel_all_rows=True` 25 s against 60 s. A frame with few distinct rows gains less, about a
fifth to a quarter, since there is little left to split. A frame of a few tens of thousands of rows gains little or
nothing.

### Speed and memory

With the optional extra `hgam[fast]` (`pip install "hgam[fast]"`, which installs Numba), a discrete `hgam.bam` fit
whose rows repeat (whole-year ages and policy years, for example) forms X'WX and X'Wz with compiled loops over its
distinct rows, like mgcv's C, instead of NumPy's chunked products. This happens without any option, wherever at
most 90% of the binned rows are distinct. The result is the same up to rounding.

Where nearly every row is distinct, the extra does nothing unless you ask: `hgam.bam(..., kernel_all_rows=True)`
runs the compiled loops on every row. Use it for large frames of mostly distinct rows. Skip it for smaller ones:

| made-up frame, one thread, hgam 0.2.0 | default | `kernel_all_rows=True` |
|---|---|---|
| 10^6 rows | 63 s, 0.4 GB | 61 s, 0.8 GB |
| 10^7 rows | 659 s, 2.5 GB | 454 s, 4.3 GB |

The option costs about 70% more memory at 10^7 rows. The 8 GB peak that hgam meets at 3 x 10^7 rows applies to
the default configuration only. With `kernel_all_rows=True` at that size, expect more. Without Numba installed the
option is refused. The first fit after install spends about 2 s compiling the loops, and Numba caches them on disk
for later runs. Results differ from the default only in summation order, well inside every key-result gate.

## What it is for

Models of the form mgcv users write as `s(x) + s(x, by = f) + ti(x, z) + s(f, x, bs = "sz")`: smooths
that vary by group, with shared and group-level shapes. The acceptance test is one such model, fitted
exactly as written in R. See [docs/SCOPE.md](https://github.com/jonathancrawford05/hgam/blob/main/docs/SCOPE.md).

## Licence

hgam is a port of mgcv, which is licensed GPL (>= 2), so hgam is distributed under
**GPL-2.0-or-later**. mgcv is by Simon N. Wood. See [docs/adr/0001-licence.md](https://github.com/jonathancrawford05/hgam/blob/main/docs/adr/0001-licence.md).

## Development

```bash
uv sync --extra dev
make test      # pytest, including the exit test (tests/test_exit.py)
make lint
make fixtures  # regenerate mgcv reference fixtures (needs R with mgcv)
```

Reference numbers come from mgcv run inside the pinned
[R-Gam-base](https://github.com/jonathancrawford05/R-Gam-base) image and are committed under
`tests/fixtures`, so the test suite needs no R.
