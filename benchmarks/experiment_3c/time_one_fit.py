"""Time one exit-formula fit on the large frame, on the dense or the compact design (experiment 3c).

Usage, from the repository root: ``python benchmarks/experiment_3c/time_one_fit.py N MODE ETA_OUT``, with
``MODE`` ``dense`` (``fit_engine_bam`` gets no compact design, so ``bam_fitd`` uses
``_weighted_cross_products``) or ``compact``. Writes the fitted eta to ``ETA_OUT`` (``.npy``) so the two
modes can be compared. Run with ``OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1``.
"""

import sys
import time

import numpy as np

sys.path.insert(0, "benchmarks")
import large_frame as lf  # noqa: E402

import hgam.frontend.bam_fit as bf  # noqa: E402

n, mode, out = int(sys.argv[1]), sys.argv[2], sys.argv[3]
data = lf.frame(n)
if mode == "dense":
    bf._compact_or_none = lambda *args: None
start = time.perf_counter()
fit = lf.fit(data)
elapsed = time.perf_counter() - start
np.save(out, fit.eta)
print(mode, n, round(elapsed, 2))
