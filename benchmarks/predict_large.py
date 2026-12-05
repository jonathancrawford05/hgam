"""One discrete fit and one ``predict(se_fit=True)`` over every row of the large frame: time and peak memory.

Usage: ``python benchmarks/predict_large.py --n N [--whole-years] [--profile FILE]``

PLAN 0.2 slice 4's measurement (``docs/findings/0003-large-frame.md``, "Slice 4"). Builds
``benchmarks/large_frame.py``'s frame, fits the exit formula once, then predicts on the whole frame through
``GamFit.predict`` (``predict.bamd``'s path). Peak resident memory is read per phase from ``VmHWM``, which
is reset between phases by writing 5 to ``/proc/self/clear_refs`` (Linux), so the predict peak is not the
fit's. Run with ``OPENBLAS_NUM_THREADS=1`` as ``large_frame.py`` is. ``--profile`` writes a cProfile of the
predict call. hgam's own measurement; no mgcv counterpart.
"""

import argparse
import cProfile
import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
from large_frame import fit, frame


def _status_mb(key: str) -> float:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(key + ":"):
            return int(line.split()[1]) / 1024.0
    raise RuntimeError(f"{key} not in /proc/self/status")


def _reset_peak() -> None:
    gc.collect()
    Path("/proc/self/clear_refs").write_text("5")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--whole-years", action="store_true")
    parser.add_argument("--profile", default=None)
    args = parser.parse_args(argv)
    data = frame(args.n, args.whole_years)
    base = _status_mb("VmRSS")
    _reset_peak()
    t0 = time.perf_counter()
    b = fit(data)
    fit_s = time.perf_counter() - t0
    fit_peak = _status_mb("VmHWM")
    _reset_peak()
    before = _status_mb("VmRSS")
    t0 = time.perf_counter()
    if args.profile:
        prof = cProfile.Profile()
        eta, se = prof.runcall(b.predict, data, se_fit=True)
        prof.dump_stats(args.profile)
    else:
        eta, se = b.predict(data, se_fit=True)
    predict_s = time.perf_counter() - t0
    predict_peak = _status_mb("VmHWM")
    out = {
        "n": args.n,
        "whole_years": args.whole_years,
        "frame_rss_mb": base,
        "fit_s": fit_s,
        "fit_peak_rss_mb": fit_peak,
        "predict_s": predict_s,
        "rss_before_predict_mb": before,
        "predict_peak_rss_mb": predict_peak,
        "eta_finite": bool(np.all(np.isfinite(eta))),
        "se_finite": bool(np.all(np.isfinite(se))),
    }
    print(json.dumps(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
