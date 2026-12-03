"""cProfile of one exit-formula fit at 10^5 rows (experiment 3c).

Usage, from the repository root: ``python benchmarks/experiment_3c/profile_fit.py``. Prints the 14
functions with the largest own time. Run with ``OPENBLAS_NUM_THREADS=1``.
"""

import cProfile
import pstats
import sys

sys.path.insert(0, "benchmarks")
import large_frame as lf  # noqa: E402

data = lf.frame(100_000)
profiler = cProfile.Profile()
profiler.runcall(lf.fit, data)
pstats.Stats(profiler).sort_stats("tottime").print_stats(14)
