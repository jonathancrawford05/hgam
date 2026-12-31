"""The one-machine benchmark (docs/PLAN.md 0.6, slice 1; docs/findings/0005-0-2-time-gate.md, section 1).

Usage: ``python benchmarks/pairs.py --n N --out DIR [--frame production] [--whole-years] [--pairs 3]
[--nthreads 1] [--kernel-all-rows] [--rscript "Rscript"] [--alone]``

Runs mgcv and hgam in turn on this machine, mgcv then hgam, ``--pairs`` times, and prints ``compare.py``'s
table for the pairs. Each run is a process of its own (``large_frame.R`` and ``large_frame.py``, or the
``production_frame`` two): it builds the same made-up frame, fits once to warm up, then times one fit, so the
two sides never run at once and neither keeps memory from an earlier run. Time is judged on the median of the
per-pair ratios. ``--alone`` leaves mgcv out, for a size it cannot fit on the machine.

``--rscript`` is the command that stands for ``Rscript``, split as a shell would: ``bench.yml`` passes a
``docker run`` of the pinned image. Paths are given to it relative to the repository's root, where every run
is started.

``--nthreads`` is ``bam``'s argument on both sides. BLAS stays on one thread on both whatever it is, set in
the environment: mgcv's documentation of ``nthreads`` advises against giving it more than one beside a BLAS
with threads of its own, since the two multiply and slow the fit, and hgam holds BLAS to one itself.
``OMP_NUM_THREADS`` is 1 too; it does not limit mgcv's threads, which its C code asks for by number.

The exit code is ``compare.py``'s (0 when every gate is met, 1 on a miss); a run that fails stops the
benchmark, with the records made so far left in ``DIR``.
"""

import argparse
import importlib.util
import os
import shlex
import subprocess
import sys
from pathlib import Path
from types import ModuleType

ROOT = Path(__file__).resolve().parent.parent

THREAD_VARIABLES = ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "VECLIB_MAXIMUM_THREADS")
"""``VECLIB_MAXIMUM_THREADS`` is for Accelerate, which NumPy and SciPy use on Apple silicon."""


def _compare() -> ModuleType:
    spec = importlib.util.spec_from_file_location("bench_compare", ROOT / "benchmarks" / "compare.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def commands(args: argparse.Namespace, pair: int) -> list[tuple[list[str], str]]:
    """The commands of one pair with the record each writes, in the order they run: mgcv, then hgam."""
    n, script = str(args.n), "production_frame" if args.frame == "production" else "large_frame"
    out = Path(os.path.relpath(Path(args.out).resolve(), ROOT))
    h_file, m_file = (out / f"hgam-{pair}.json").as_posix(), (out / f"mgcv-{pair}.json").as_posix()
    hgam = [sys.executable, f"benchmarks/{script}.py", "--n", n, "--out", h_file, "--repeats", "1"]
    mgcv = [*shlex.split(args.rscript), f"benchmarks/{script}.R", n, m_file, "1"]
    if args.whole_years:
        hgam.append("--whole-years")
        mgcv.append("whole-years")
    if args.nthreads != 1:
        hgam += ["--nthreads", str(args.nthreads)]
        mgcv.append(f"nthreads={args.nthreads}")
    if args.kernel_all_rows:
        hgam.append("--kernel-all-rows")
    if args.distinct_share is not None:
        hgam += ["--distinct-share", args.distinct_share]
    runs = [(mgcv, m_file), (hgam, h_file)]
    return runs[1:] if args.alone else runs


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--out", required=True, help="directory for the records")
    parser.add_argument("--frame", choices=["synthetic", "production"], default="synthetic")
    parser.add_argument("--whole-years", action="store_true", help="the whole-year frame, on both sides")
    parser.add_argument("--distinct-share", default=None, help="hgam's DISTINCT_SHARE (large_frame.py)")
    parser.add_argument("--kernel-all-rows", action="store_true", help="hgam's option (needs hgam[fast])")
    parser.add_argument("--nthreads", type=int, default=1, help="bam's nthreads, on both sides")
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--rscript", default="Rscript", help="the command that runs mgcv's side")
    parser.add_argument("--alone", action="store_true", help="hgam only, for a size mgcv cannot fit here")
    args = parser.parse_args(argv)
    if min(args.n, args.pairs, args.nthreads) < 1:
        parser.error("--n, --pairs and --nthreads must be at least 1")
    if args.frame == "production" and (args.whole_years or args.distinct_share or args.kernel_all_rows):
        parser.error(
            "--whole-years, --distinct-share and --kernel-all-rows are not defined for the production frame"
        )
    Path(args.out).mkdir(parents=True, exist_ok=True)
    env = {**os.environ, **dict.fromkeys(THREAD_VARIABLES, "1")}
    records = []
    for pair in range(1, args.pairs + 1):
        written = []
        for command, record in commands(args, pair):
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            written.append(str(ROOT / record))
        records += reversed(written)  # compare.py takes hgam's record first
    return _compare().main([*(["--alone"] if args.alone else []), *records])


if __name__ == "__main__":
    raise SystemExit(main())
