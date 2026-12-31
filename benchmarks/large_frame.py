"""The large-frame benchmark of docs/PLAN.md ("0.2: speed and large data"), hgam's side.

Usage: ``python benchmarks/large_frame.py --n N --out FILE``

Builds the synthetic frame of ``n`` rows that ``benchmarks/large_frame.R`` builds in R (the same values, from
exact integer arithmetic in doubles below 2^53), fits the exit formula with ``hgam.bam(..., discrete=True,
select=True, nthreads=1)`` and the section 3 knots (``oracle/make_fixtures.R``), and writes JSON with ``n``,
``time_s`` (median of three fits after one warm-up), ``peak_rss_mb``, ``edf`` per term, ``sp``, and ``eta``
and ``se`` at the 1-based ``rows`` ``round(seq(1, n, length = 1000))``. Time with ``OPENBLAS_NUM_THREADS=1``
and ``OMP_NUM_THREADS=1``, as ``.github/workflows/bench.yml`` does. ``benchmarks/compare.py`` checks the two
files.
"""

import argparse
import gc
import importlib.metadata
import json
import os
import platform
import resource
import statistics
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np

import hgam
from hgam.engine import discrete_ops
from hgam.frontend import discrete_design
from hgam.frontend.api import Factor
from hgam.frontend.discrete import discretise_frame

P = 2147483647  # 2^31 - 1, prime
"""Every hash is (i^2 + b i + c) mod P, then times a MINSTD multiplier (below 70000) mod P: i^2 < 2^53 up to
i = 9.4e7 and every product stays below 2^53, so R's doubles and NumPy's int64 agree exactly."""

STREAMS = {  # name: (b, c, multiplier)
    "age": (3, 7, 48271),
    "dur": (5, 11, 16807),
    "year": (7, 13, 69621),
    "face": (11, 17, 39373),
    "smoke": (13, 19, 40692),
    "expo": (17, 23, 40014),
    "noise": (19, 29, 48271),
    "u_hi": (23, 31, 16807),
    "u_lo": (29, 37, 69621),
}

KNOTS = {
    "PolYear": [1.0, 2.0, 3.0, 5.0, 10.0, 21.0],
    "AttdAge": [1.0, 2.0, 4.0, 7.0, 14.0, 18.0, 24.0, 35.0, 50.0, 70.0, 85.0, 90.0, 95.0],
}
"""``my_knots`` of ``oracle/make_fixtures.R`` section 3."""

FORMULA = (
    "DthCnt / ExposCnt ~ FaceSize + Smoke + FaceSize:Smoke"
    " + s(AttdAge, k=13, bs='cr') + s(PolYear, k=6, bs='cr')"
    " + ti(AttdAge, PolYear, k=c(13, 6), bs='cr')"
    " + s(FaceSize, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(Smoke, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(FaceSize, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(Smoke, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(AttdAge, by=StudyYear_C, k=13, bs='cr')"
)
"""The exit formula as ``tests/test_exit.py`` writes it."""


def _hash(i: np.ndarray, stream: str) -> np.ndarray:
    b, c, a = STREAMS[stream]
    return ((i * i + b * i + c) % P) * a % P


def frame_integers(i: np.ndarray) -> dict[str, np.ndarray]:
    """The frame's integer codes at 0-based row indices ``i`` (int64), from which :func:`frame` derives its
    columns. ``tests/test_benchmarks.py`` holds these to R's (``oracle/make_fixtures.R`` section 51)."""
    i = np.asarray(i, dtype=np.int64)
    age = 40 + _hash(i, "age") % 3761  # 40 * AttdAge, 40 .. 3800
    dur = _hash(i, "dur") % 2001  # 100 * (PolYear - 1), 0 .. 2000
    year = _hash(i, "year") % 18  # StudyYear_C + 8.5, 0 .. 17
    face = _hash(i, "face") % 2  # 1 is "High"
    smoke = (_hash(i, "smoke") % 5 == 0).astype(np.int64)  # 1 is "S", a fifth of rows
    expo = 200 + _hash(i, "expo") % 4801
    # Death rate, as an exact integer: q = r3 / 1.52e9 (r3 below 3.2e8). Each factor is a ratio of integers,
    # and the floors keep every intermediate below 2^53 in R's doubles.
    r1 = (240_000_000 + age**3) // 80_000  # per 1e7: Gompertz-like rise in age, 3e-4 to 6.9e-2
    smoke_num = 7600 + smoke * (11400 - 2 * age)  # / 7600: smokers 2.1 times at 40, 1.5 times at 95
    face_num = 10000 - face * (3000 - dur)  # / 10000: "High" 0.7 times at PolYear 1, 1.1 times at 21
    s2 = 2 * year - 17  # 2 * StudyYear_C, odd, -17 .. 17
    r2 = (r1 * smoke_num * face_num) // 1_000_000 * (1000 + np.minimum(dur, 1000)) * (1000 - 6 * s2)
    r3 = r2 // 1_000_000
    expected = expo * r3 * (900 + _hash(i, "noise") % 201)  # deaths times 1.52e12, below 1.8e15
    u = (_hash(i, "u_hi") % 760_000) * 2_000_000 + _hash(i, "u_lo") % 2_000_000  # 0 .. 1.52e12 - 1
    deaths = (expected + u) // 1_520_000_000_000  # stochastic rounding of the expected count
    return {
        "age": age,
        "dur": dur,
        "year": year,
        "face": face,
        "smoke": smoke,
        "expo": expo,
        "deaths": deaths,
    }


def frame(n: int, whole_years: bool = False) -> dict[str, Any]:
    """The benchmark frame of ``n`` rows, as ``hgam.bam`` takes it. With ``whole_years``, ``AttdAge`` and
    ``PolYear`` are floored to whole years, as real experience data hold them (``make_fixtures.R`` 55b)."""
    z = frame_integers(np.arange(n, dtype=np.int64))
    age = 1.0 + (z["age"] - 40) / 40.0
    dur = 1.0 + z["dur"] / 100.0
    if whole_years:
        age, dur = np.floor(age), np.floor(dur)
    return {
        "AttdAge": age,
        "PolYear": dur,
        "StudyYear_C": z["year"] - 8.5,
        "FaceSize": Factor(np.array(["Low", "High"])[z["face"]], levels=["Low", "High"]),
        "Smoke": Factor(np.array(["NS", "S"])[z["smoke"]], levels=["NS", "S"]),
        "ExposCnt": z["expo"].astype(np.float64),
        "DthCnt": z["deaths"].astype(np.float64),
    }


def sample_rows(n: int) -> np.ndarray:
    """R's ``round(seq(1, n, length = 1000))``, 1-based. ``seq`` gives ``from + (0:(m-2)) * by`` and then
    ``to``; ``round`` is half to even, as ``np.round``."""
    m = min(1000, n)
    if m == 1:
        return np.array([1], dtype=np.int64)
    by = (n - 1.0) / (m - 1)
    x = 1.0 + np.arange(m - 1, dtype=np.float64) * by
    return np.round(np.append(x, float(n))).astype(np.int64)


def fit(data: dict[str, Any], kernel_all_rows: bool = False, nthreads: int = 1) -> Any:
    return hgam.bam(
        FORMULA,
        data=data,
        family="binomial",
        link="cloglog",
        weights="ExposCnt",
        knots=KNOTS,
        method="fREML",
        discrete=True,
        select=True,
        nthreads=nthreads,
        kernel_all_rows=kernel_all_rows,
    )


def timed(f: Callable[[], Any], repeats: int = 3) -> tuple[Any, list[float]]:
    """One warm-up, then ``repeats`` timed calls; returns the last result and the times. A collection runs
    before each timed call, outside the timing, as ``large_frame.R`` runs ``gc()``."""
    out = f()
    times = []
    for _ in range(repeats):
        gc.collect()
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return out, times


def maxrss_mb(maxrss: float, platform: str) -> float:
    """``ru_maxrss`` in MB: it is in KB on Linux and in bytes on macOS (``platform`` ``"darwin"``)."""
    return maxrss / (1024.0 * 1024.0) if platform == "darwin" else maxrss / 1024.0


def peak_rss_mb() -> float:
    """Peak resident set size of this process."""
    return maxrss_mb(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss, sys.platform)


def cpu_name() -> str:
    """The processor's name: ``/proc/cpuinfo``'s first model name on Linux, as ``large_frame.R``'s
    ``bench_setup`` reads it; elsewhere the machine type, as R's ``Sys.info()`` gives it."""
    try:
        with open("/proc/cpuinfo") as fh:
            for line in fh:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.machine()


def package_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def setup_record(nthreads: int = 1) -> dict[str, Any]:
    """The machine, the BLAS and the thread settings of this run, as ``large_frame.R``'s ``bench_setup``
    records mgcv's. ``compare.py`` checks that both sides had the same machine and thread counts."""
    blas = np.show_config(mode="dicts")["Build Dependencies"]["blas"]
    return {
        "cpu": cpu_name(),
        "cores": os.cpu_count(),
        "nthreads": nthreads,
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", ""),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", ""),
        "blas": f"{blas.get('name', '?')} {blas.get('version', '')}".strip(),
    }


def deviance_record(b: Any) -> dict[str, float]:
    """``summary()``'s deviance figures, as ``large_frame.R``'s ``bench_deviance`` records mgcv's: the
    residual and null deviance (the null as the fit's path sets it), deviance explained and ``r.sq``.
    ``compare.py`` reports them beside the key results; they are not gated."""
    s = b.summary()
    return {
        "deviance": float(s.deviance),
        "null_deviance": float(s.null_deviance),
        "dev_expl": float(s.deviance_explained),
        "r_sq": float(s.r_sq),
    }


def run(
    n: int,
    repeats: int = 3,
    whole_years: bool = False,
    kernel_all_rows: bool = False,
    nthreads: int = 1,
) -> dict[str, Any]:
    kind = "whole_years" if whole_years else "synthetic"
    return run_data(frame(n, whole_years), n, repeats, kernel_all_rows, kind, nthreads)


def run_data(
    data: dict[str, Any],
    n: int,
    repeats: int = 3,
    kernel_all_rows: bool = False,
    frame_kind: str = "synthetic",
    nthreads: int = 1,
) -> dict[str, Any]:
    """Time the exit fit on ``data`` (``n`` rows) and record it, as :func:`run` does for the synthetic frame.
    ``benchmarks/compare_private.py`` calls it on a frame read from a file."""
    b, times = timed(lambda: fit(data, kernel_all_rows, nthreads), repeats)
    rows = sample_rows(n)
    binned = discretise_frame(b.model, b.encode(data))
    at = {k: np.asarray(v)[rows - 1] for k, v in binned.items()}
    _, se = b.predict(at, se_fit=True, encoded=True)
    edf = {label: float(v) for label, v in b.edf_per_term.items()}
    return {
        "side": "hgam",
        "version": hgam.__version__,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": package_version("scipy"),
        "numba": package_version("numba"),
        "setup": setup_record(nthreads),
        "n": int(n),
        "time_s": statistics.median(times),
        "times_s": times,
        "peak_rss_mb": peak_rss_mb(),
        "kernel": discrete_ops._KERNEL is not None,
        "distinct_share": discrete_design.DISTINCT_SHARE,
        "kernel_all_rows": kernel_all_rows,
        "frame": frame_kind,
        "converged": bool(b.converged),
        "labels": list(b.smooth_labels),
        "n_coef": int(b.coef.size),
        "n_sp": int(b.log_lambda.size),
        "rank": int(b.coef_full.size - len(b.pivoted_columns)),
        "edf": edf,
        "sp": [float(v) for v in np.exp(b.log_lambda)],
        "rows": [int(r) for r in rows],
        "eta": [float(v) for v in np.asarray(b.eta)[rows - 1]],
        "se": [float(v) for v in se],
        **deviance_record(b),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--repeats", type=int, default=3, help="timed fits after the warm-up (default 3)")
    parser.add_argument(
        "--whole-years", action="store_true", help="AttdAge and PolYear floored to whole years"
    )
    parser.add_argument(
        "--distinct-share",
        type=float,
        default=None,
        help="override hgam's DISTINCT_SHARE for this run (measurement only; 1.0 puts the row reduction, and "
        "with the extra 'fast' the compiled XWXd kernel, on every row)",
    )
    parser.add_argument(
        "--kernel-all-rows",
        action="store_true",
        help="fit with bam(..., kernel_all_rows=True): the compiled kernel on every row (needs hgam[fast])",
    )
    parser.add_argument(
        "--nthreads", type=int, default=1, help="bam's nthreads (needs hgam[threads] above 1)"
    )
    args = parser.parse_args(argv)
    if args.distinct_share is not None:
        if not 0.0 < args.distinct_share <= 1.0:
            parser.error("--distinct-share must be in (0, 1]")
        discrete_design.DISTINCT_SHARE = args.distinct_share
    result = run(args.n, args.repeats, args.whole_years, args.kernel_all_rows, args.nthreads)
    with open(args.out, "w") as fh:
        json.dump(result, fh, indent=1)
    print(
        f"hgam n={args.n} time_s={result['time_s']:.3f} peak_rss_mb={result['peak_rss_mb']:.0f}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
