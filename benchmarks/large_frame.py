"""The large-frame benchmark of docs/PLAN.md ("0.2: speed and large data"), hgam's side.

Builds the synthetic frame of n rows that ``benchmarks/large_frame.R`` builds, fits the exit formula with
``hgam.bam(..., discrete=True, select=True, nthreads=1)`` and the section 3 knots, and writes JSON with the
fields ``benchmarks/compare.py`` reads: ``n``, ``time_s`` (median of three fits after one warm-up),
``peak_rss_mb``, ``labels``, ``n_coef``, ``n_sp``, ``edf`` per term, ``sp``, ``rows`` and ``eta`` and ``se``
at those rows, and ``frame_check`` (exact integer sums that show both sides built the same frame).

The frame uses only operations IEEE 754 rounds correctly (+, -, *, /, sqrt, floor) on doubles, applied in the
same order in both languages, and integers below 2^53, so R and NumPy build it bit for bit. Constants are
written as ratios of integers, because R's parser does not promise a correctly rounded decimal literal.

Time with ``OPENBLAS_NUM_THREADS=1`` and ``OMP_NUM_THREADS=1`` (the bench workflow sets both).

Usage: uv run python benchmarks/large_frame.py --n N --out FILE [--reps 3]
"""

import argparse
import json
import resource
import statistics
import sys
import time
from pathlib import Path

import numpy as np

import hgam
from hgam.frontend.api import GamFit
from hgam.frontend.discrete import discretise_frame

HGAM_FORMULA = (
    "DthCnt / ExposCnt ~ FaceSize + Smoke + FaceSize:Smoke"
    " + s(AttdAge, k=13, bs='cr') + s(PolYear, k=6, bs='cr')"
    " + ti(AttdAge, PolYear, k=c(13, 6), bs='cr')"
    " + s(FaceSize, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(Smoke, AttdAge, bs='sz', k=13, xt=list(bs='cr'))"
    " + s(FaceSize, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(Smoke, PolYear, bs='sz', k=6, xt=list(bs='cr'))"
    " + s(AttdAge, by=StudyYear_C, k=13, bs='cr')"
)
# Section 3's my_knots (oracle/make_fixtures.R).
KNOTS = {
    "PolYear": [1, 2, 3, 5, 10, 21],
    "AttdAge": [1, 2, 4, 7, 14, 18, 24, 35, 50, 70, 85, 90, 95],
}
PRIME = 67108859  # the largest prime below 2^26, so x * x stays below 2^53
N_SAMPLE = 1000


def _mix(x: np.ndarray) -> np.ndarray:
    return ((x * x + 12345) % PRIME * 48271 + 11) % PRIME


def _hash(i: np.ndarray, k: int) -> np.ndarray:
    """Integer hash of row i under salt k, in [0, PRIME); every intermediate is an integer below 2^53."""
    return _mix(_mix((i + k * 1000003) % PRIME))


def build_frame(n: int) -> dict[str, np.ndarray]:
    """The benchmark frame of n rows (n < PRIME), the same values as large_frame.R's build_frame(n)."""
    if not 1 <= n < PRIME:
        raise ValueError(f"n must be in [1, {PRIME}); got {n}")
    i = np.arange(n, dtype=np.int64)
    h = {k: _hash(i, k) for k in range(1, 10)}
    age = 1 + (h[1] % 9401).astype(np.float64) / 100
    year = 1 + (h[2] % 2001).astype(np.float64) / 100
    study = (h[3] % 1701).astype(np.float64) / 100 - 8.5
    high = h[4] % 2 == 1
    smoker = h[5] % 5 == 0
    expos = (200 + h[6] % 4801).astype(np.float64)
    a = age / 95
    q = 2 / 10000 + 12 / 100 * (a * a * a)
    q = q * (6 / 10 + 4 / 10 * year / (year + 3))
    q = q * (1 + 1 / 10 * a * (year / 21))
    q = np.where(smoker, q * (18 / 10 - 6 / 10 * (a - 0.5)), q)
    q = np.where(high, q * (8 / 10), q)
    q = q * (1 - 12 / 1000 * study)
    mu = expos * q
    u7, u8, u9 = (h[k].astype(np.float64) / PRIME for k in (7, 8, 9))
    z = (u7 + u8 + u9 - 1.5) * 2
    deaths = np.floor(mu + z * np.sqrt(mu) + 0.5)
    deaths = np.minimum(np.maximum(deaths, 0.0), expos)
    return {
        "AttdAge": age,
        "PolYear": year,
        "StudyYear_C": study,
        "FaceSize": np.where(high, "High", "Low"),
        "Smoke": np.where(smoker, "S", "NS"),
        "ExposCnt": expos,
        "DthCnt": deaths,
    }


def frame_check(data: dict[str, np.ndarray]) -> dict[str, int]:
    """Exact integer sums over the frame; large_frame.R computes the same ones."""
    return {
        "DthCnt": int(data["DthCnt"].sum(dtype=np.float64)),
        "ExposCnt": int(data["ExposCnt"].sum(dtype=np.float64)),
        "AttdAge_x100": int(np.rint(data["AttdAge"] * 100).astype(np.int64).sum()),
        "PolYear_x100": int(np.rint(data["PolYear"] * 100).astype(np.int64).sum()),
        "StudyYear_C_x100": int(np.rint(data["StudyYear_C"] * 100).astype(np.int64).sum()),
        "FaceSize_High": int(np.sum(data["FaceSize"] == "High")),
        "Smoke_S": int(np.sum(data["Smoke"] == "S")),
    }


def sample_rows(n: int) -> np.ndarray:
    """R's round(seq(1, n, length.out = 1000)), 1-based (seq.default's arithmetic; round half to even)."""
    if n < N_SAMPLE:
        return np.arange(1, n + 1, dtype=np.int64)
    n1 = N_SAMPLE - 1
    by = (n - 1) / n1
    seq = np.concatenate([[1.0], 1 + np.arange(1, n1, dtype=np.float64) * by, [float(n)]])
    return np.rint(seq).astype(np.int64)


def fit(data: dict[str, np.ndarray]) -> GamFit:
    return hgam.bam(
        HGAM_FORMULA,
        data=data,
        family="binomial",
        link="cloglog",
        weights="ExposCnt",
        knots=KNOTS,
        discrete=True,
        select=True,
        nthreads=1,
    )


def peak_rss_mb() -> float:
    """Peak resident set size of this process, in MB (ru_maxrss is in KB on Linux)."""
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def run(n: int, reps: int = 3) -> dict[str, object]:
    data = build_frame(n)
    model = fit(data)  # warm-up
    times = []
    for _ in range(reps):
        t0 = time.perf_counter()
        model = fit(data)
        times.append(time.perf_counter() - t0)
    rows = sample_rows(n)
    sub = {name: column[rows - 1] for name, column in discretise_frame(model.model, data).items()}
    _, se = model.predict(sub, se_fit=True)
    labels = list(model.smooth_labels)
    return {
        "side": "hgam",
        "version": hgam.__version__,
        "n": n,
        "time_s": statistics.median(times),
        "times_s": times,
        "peak_rss_mb": peak_rss_mb(),
        "converged": bool(model.converged),
        "labels": labels,
        "n_coef": int(model.coef.size),
        "n_sp": int(model.log_lambda.size),
        "edf": {label: float(model.edf_per_term[label]) for label in model.edf_per_term},
        "sp": np.exp(model.log_lambda).tolist(),
        "rows": rows.tolist(),
        "eta": np.asarray(model.eta)[rows - 1].tolist(),
        "se": np.asarray(se).tolist(),
        "frame_check": frame_check(data),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reps", type=int, default=3, help="timed fits after the warm-up (default 3)")
    args = parser.parse_args(argv)
    result = run(args.n, args.reps)
    args.out.write_text(json.dumps(result, indent=1))
    print(
        f"hgam n={args.n} time {result['time_s']:.2f} s, peak RSS {result['peak_rss_mb']:.0f} MB",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
