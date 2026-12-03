"""Share of unique final-marginal index pairs per data row in the large frame's compact design.

Experiment 3c. Usage, from the repository root: ``python benchmarks/experiment_3c/pair_share.py``. Prints,
at 10^5 and 10^6 rows, the index columns of the terms' final marginals, each marginal's number of unique
rows, and the smallest and largest ``unique pairs / n`` over pairs of index columns whose marginals have
more than two rows.
"""

import sys

import numpy as np

sys.path.insert(0, "benchmarks")
import large_frame as lf  # noqa: E402

import hgam.frontend.api as api  # noqa: E402
from hgam.frontend.discrete_design import compact_design  # noqa: E402


class _Stop(Exception):
    pass


for n in (100_000, 1_000_000):
    seen: dict = {}
    original = api.fit_engine_bam

    def capture(model, data, y, seen=seen):
        seen["cd"] = compact_design(model, data, y)
        raise _Stop

    api.fit_engine_bam = capture
    try:
        lf.fit(lf.frame(n))
    except _Stop:
        pass
    finally:
        api.fit_engine_bam = original
    cd = seen["cd"]
    cols = sorted({int(cd.ks[cd.ts[t] + cd.dt[t] - 1, 0]) for t in range(len(cd.ts))})
    rows = {c: cd.X[[q for q in range(len(cd.X)) if cd.ks[q, 0] == c][0]].shape[0] for c in cols}
    shares = [
        np.unique(cd.k[:, a].astype(np.int64) * rows[b] + cd.k[:, b]).size / n
        for a in cols
        for b in cols
        if a < b and rows[a] > 2 and rows[b] > 2
    ]
    print(
        n,
        "index columns",
        cols,
        "rows",
        rows,
        f"unique pairs / n: min {min(shares):.3f} max {max(shares):.3f}",
    )
