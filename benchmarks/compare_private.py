"""Compare hgam and mgcv on a frame read from a file, printing only gate margins, times and peak memory.

Usage: ``python benchmarks/compare_private.py FILE.csv [--repeats N] [--rscript PATH]``

docs/PLAN.md "0.2: speed and large data", slice 8: Jonathan runs this on his own machine against a private
frame, which never enters the repository. The file is a CSV with a header and the exit formula's columns
(:data:`NUMERIC` and :data:`FACTORS`; other columns are ignored). Each side runs in its own process, one after
the other: hgam (``--side hgam``, this script) and mgcv (``benchmarks/compare_private.R``). Each fits the exit
formula as ``benchmarks/large_frame.py`` and ``large_frame.R`` do (``bam(discrete = TRUE, select = TRUE,
nthreads = 1)``, section 3's knots; median of ``--repeats`` fits after one warm-up), and writes the record
``benchmarks/compare.py`` reads. Both records go to a temporary directory that is deleted on exit. This
script prints ``compare.py``'s table: counts, the largest differences, times and peak memory. It never prints
a covariate, a response, a fitted value or a factor level.

Both readers code the factors the same way: levels in C-locale order (R's ``sort(unique(x), method =
"radix")``), so the result does not depend on the machine's locale. A missing, non-numeric or non-finite
value in a column the model reads is refused, and blank lines are skipped, as ``read.csv`` skips them. Parquet
is not read: that would need a reader that is not a dependency. Run with ``OPENBLAS_NUM_THREADS=1`` and
``OMP_NUM_THREADS=1`` to time one thread against one thread; on Apple silicon, where NumPy and SciPy use
Accelerate, also ``VECLIB_MAXIMUM_THREADS=1``. Peak memory is ``ru_maxrss`` for hgam (KB on Linux, bytes on
macOS). For mgcv it is ``VmHWM`` on Linux; on macOS it is the RSS at the end of the run (from ``ps``), a lower
bound on the peak. mgcv's memory is reported, not gated.
"""

import argparse
import csv
import importlib.util
import itertools
import json
import subprocess
import sys
import tempfile
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from hgam.frontend.api import Factor, r_factor_levels

HERE = Path(__file__).resolve().parent

NUMERIC = ("AttdAge", "PolYear", "StudyYear_C", "ExposCnt", "DthCnt")
FACTORS = ("FaceSize", "Smoke")
CHUNK_ROWS = 1_000_000
"""Rows parsed per step, so reading holds one chunk of strings at a time, not the whole file's."""


def _load(name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(f"bench_{name}", HERE / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def read_csv(path: str | Path) -> tuple[dict[str, Any], int]:
    """The exit formula's columns of the CSV at ``path`` and its row count. Numeric columns are float64;
    factors are :class:`~hgam.frontend.api.Factor` with levels in C-locale order. Refuses a missing column,
    an empty or ``NA`` cell (a row shorter than the header has empty cells, as ``read.csv`` pads it), and a
    numeric cell that is not a finite number. Blank lines are skipped, as ``read.csv`` skips them."""
    numeric: dict[str, list[np.ndarray]] = {name: [] for name in NUMERIC}
    factors: dict[str, list[np.ndarray]] = {name: [] for name in FACTORS}
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise SystemExit(f"{path}: the file is empty.")
        missing = [name for name in NUMERIC + FACTORS if name not in header]
        if missing:
            raise SystemExit(f"{path}: missing column(s) {', '.join(missing)}.")
        at = {name: header.index(name) for name in NUMERIC + FACTORS}
        # An empty line (csv gives []) is skipped, as read.csv skips it. A line of spaces or of empty cells
        # such as ",,,,,," is kept, and refused as missing values, as private_read refuses it.
        rows = (row for row in reader if row)
        n = 0
        while True:
            chunk = list(itertools.islice(rows, CHUNK_ROWS))
            if not chunk:
                break
            for name, j in at.items():
                cells = [row[j] if j < len(row) else "" for row in chunk]
                if any(c in ("", "NA") for c in cells):
                    raise SystemExit(f"{path}: column {name} has a missing value; it is refused.")
                if name in NUMERIC:
                    try:
                        values = np.array(cells, dtype=np.float64)
                    except ValueError:
                        values = np.array([np.nan])
                    if not np.isfinite(values).all():
                        raise SystemExit(f"{path}: column {name} has a value that is not a finite number.")
                    numeric[name].append(values)
                else:
                    factors[name].append(np.array(cells, dtype=np.str_))
            n += len(chunk)
            del chunk
    if n == 0:
        raise SystemExit(f"{path}: the file has no rows.")
    data: dict[str, Any] = {name: np.concatenate(parts) for name, parts in numeric.items()}
    for name, parts in factors.items():
        values = np.concatenate(parts)
        data[name] = Factor(values, levels=list(r_factor_levels(np.unique(values).tolist(), "C")))
    return data, n


def run_hgam(path: str | Path, repeats: int, kernel_all_rows: bool = False) -> dict[str, Any]:
    """hgam's record of the exit fit on the file at ``path``, as ``large_frame.py`` records the synthetic
    frame."""
    data, n = read_csv(path)
    return _load("large_frame").run_data(data, n, repeats, kernel_all_rows, "private")


def report(h: dict[str, Any], m: dict[str, Any]) -> tuple[str, bool]:
    """``compare.py``'s gate table for hgam's record ``h`` against mgcv's ``m``, and whether every gate
    holds."""
    compare = _load("compare")
    rows = compare.key_result_rows(h, m) + compare.deviance_rows(h, m) + compare.run_time_rows(h, m)
    missed = [r.quantity for r in rows if not r.ok]
    lines = [
        f"## Private frame, n = {h['n']}",
        "",
        f"hgam {h.get('version', '?')} against mgcv {m.get('version', '?')}; times are medians of "
        f"{len(h['times_s'])} / {len(m['times_s'])} fits after one warm-up.",
        "",
        compare.table(rows),
        "",
        "All gates met." if not missed else f"Missed: {', '.join(missed)}.",
    ]
    return "\n".join(lines), not missed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("file", help="CSV with the exit formula's columns")
    parser.add_argument("--repeats", type=int, default=3, help="timed fits after the warm-up (default 3)")
    parser.add_argument("--rscript", default="Rscript", help="the Rscript that runs mgcv's side")
    parser.add_argument(
        "--kernel-all-rows",
        action="store_true",
        help="hgam with bam(..., kernel_all_rows=True), the compiled kernel on every row (needs hgam[fast])",
    )
    parser.add_argument("--side", choices=["hgam"], help=argparse.SUPPRESS)
    parser.add_argument("--out", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.side == "hgam":
        with open(args.out, "w") as fh:
            json.dump(run_hgam(args.file, args.repeats, args.kernel_all_rows), fh)
        return 0
    with tempfile.TemporaryDirectory() as tmp:
        h_path, m_path = Path(tmp) / "hgam.json", Path(tmp) / "mgcv.json"
        side = [sys.executable, str(Path(__file__).resolve()), args.file, "--repeats", str(args.repeats)]
        if args.kernel_all_rows:
            side.append("--kernel-all-rows")
        subprocess.run([*side, "--side", "hgam", "--out", str(h_path)], check=True)
        subprocess.run(
            [args.rscript, str(HERE / "compare_private.R"), args.file, str(m_path), str(args.repeats)],
            check=True,
        )
        h, m = json.loads(h_path.read_text()), json.loads(m_path.read_text())
    text, ok = report(h, m)
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
