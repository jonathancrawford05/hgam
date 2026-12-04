"""Time one X'WX + X'Wz on the exit model's compact design by three routes (0.2 slice 3c, step 2).

Usage: ``python benchmarks/xwx_paths.py --n N [--integer] [--repeats R]``

Builds the large frame of ``benchmarks/large_frame.py`` (with ``--integer``, ``AttdAge`` and ``PolYear`` are
floored to whole years, as real experience data hold them, so ``discrete.mf`` does not bin them), takes the
exit model's compact design (:func:`~hgam.frontend.discrete_design.compact_design`) as ``hgam.bam`` would
build it, and times, at fixed random weights:

- ``chunked``: :meth:`CompactDesign.cross_products`, the fit's route (dense row blocks, BLAS);
- ``xwxd``: :func:`~hgam.engine.discrete_ops.xwxd` and :func:`~hgam.engine.discrete_ops.xwyd`, mgcv's route,
  with the index-pair cache kept between calls as a fit would keep it;
- ``reduced``: the weights summed over the data rows sharing one row of the referenced index columns of
  ``k`` (one ``bincount`` each), then ``cross_products`` on those unique rows. Not wired into the fit; the
  measurement behind finding 0003's question on step 2.

Prints one Markdown row per route: the times (first call, then the median of ``R`` more) and the largest
difference from ``chunked``, relative to its largest entry. Time with ``OPENBLAS_NUM_THREADS=1``.
"""

import argparse
import dataclasses
import importlib.util
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

from hgam.engine.discrete_ops import xwxd, xwyd
from hgam.frontend import api
from hgam.frontend.discrete_design import CompactDesign, compact_design

_spec = importlib.util.spec_from_file_location(
    "large_frame", Path(__file__).resolve().parent / "large_frame.py"
)
assert _spec is not None and _spec.loader is not None
large_frame = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(large_frame)


class _Captured(Exception):
    pass


def design(n: int, integer: bool) -> CompactDesign:
    """The exit model's compact design on the large frame of ``n`` rows, as ``hgam.bam`` builds it."""
    data = large_frame.frame(n)
    if integer:
        data["AttdAge"] = np.floor(data["AttdAge"])
        data["PolYear"] = np.floor(data["PolYear"])
    seen: dict[str, Any] = {}

    def capture(model: Any, arrays: Any, y: Any) -> Any:
        seen.update(model=model, data=arrays, y=y)
        raise _Captured

    original = api.fit_engine_bam
    api.fit_engine_bam = capture
    try:
        large_frame.fit(data)
    except _Captured:
        pass
    finally:
        api.fit_engine_bam = original
    return compact_design(seen["model"], seen["data"], seen["y"])


def pair_share(cd: CompactDesign) -> float:
    """The largest share of unique index pairs (unique pairs / n) over the pairs of distinct
    final-marginal index columns: on the exit model, AttdAge x PolYear (finding 0003's "pair share"),
    whichever branch of ``XWXijs`` accumulates it."""
    n = cd.k.shape[0]
    last = {int(cd.ks[t + d - 1, 0]): cd.X[t + d - 1].shape[0] for t, d in zip(cd.ts, cd.dt, strict=True)}
    share = 0.0
    cols = sorted(last)
    for a in cols:
        for b in cols:
            if a < b:
                key = cd.k[:, a].astype(np.int64) * last[b] + cd.k[:, b]
                share = max(share, np.unique(key).size / n)
    return share


def unique_rows(cd: CompactDesign) -> tuple[np.ndarray, np.ndarray]:
    """The first data row of each distinct row of ``k``'s referenced index columns, and each row's one."""
    cols = sorted({c for a, b in cd.ks for c in range(int(a), int(b))})
    key = np.zeros(cd.k.shape[0], dtype=np.int64)
    for c in cols:
        key = key * (int(cd.k[:, c].max()) + 1) + cd.k[:, c]
    _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
    return first, inverse.reshape(-1)


def timed(f: Callable[[], tuple[np.ndarray, np.ndarray]], repeats: int) -> tuple[Any, float, float]:
    t0 = time.perf_counter()
    out = f()
    first = time.perf_counter() - t0
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        out = f()
        times.append(time.perf_counter() - t0)
    return out, first, statistics.median(times) if times else first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--integer", action="store_true", help="whole-year AttdAge and PolYear")
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args(argv)
    cd = design(args.n, args.integer)
    n = cd.k.shape[0]
    rng = np.random.default_rng(1)
    w, wz = rng.uniform(0.5, 2.0, n), rng.normal(size=n)
    t0 = time.perf_counter()
    first, inverse = unique_rows(cd)
    setup = time.perf_counter() - t0
    reduced = dataclasses.replace(cd, k=cd.k[first])
    pairs: dict[Any, Any] = {}

    def by_xwxd() -> tuple[np.ndarray, np.ndarray]:
        xx = xwxd(cd.X, w, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc, cache=pairs)
        return xx, xwyd(cd.X, w, wz / w, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc)

    def by_reduced() -> tuple[np.ndarray, np.ndarray]:
        m = first.size
        wu = np.bincount(inverse, weights=w, minlength=m)
        return reduced.cross_products(wu, np.bincount(inverse, weights=wz, minlength=m))

    frame = "integer" if args.integer else "synthetic"
    share = first.size / n
    print(f"{frame} frame, n = {n}: {first.size} unique index rows ({share:.4f}), found in {setup:.2f} s")
    print(f"largest share of unique final-marginal index pairs: {pair_share(cd):.4f}")
    print("| route | first call (s) | median (s) | X'WX diff | X'Wz diff |")
    print("|---|---|---|---|---|")
    ref = None
    routes = [("chunked", lambda: cd.cross_products(w, wz)), ("xwxd", by_xwxd), ("reduced", by_reduced)]
    for name, f in routes:
        (xx, xy), t_first, t_med = timed(f, args.repeats)
        if ref is None:
            ref = (xx, xy)
        dx = np.abs(xx - ref[0]).max() / np.abs(ref[0]).max()
        dy = np.abs(xy - ref[1]).max() / np.abs(ref[1]).max()
        print(f"| {name} | {t_first:.3f} | {t_med:.3f} | {dx:.1e} | {dy:.1e} |", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
