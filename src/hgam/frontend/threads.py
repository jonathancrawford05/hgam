"""``bam``'s ``nthreads`` argument: the number of threads a discrete fit runs its products on.

mgcv counterpart: the ``nthreads`` argument of ``bam`` (bam.r), mgcv 1.9-4. In mgcv, ``nthreads`` (default 1)
is the number of OpenMP threads of mgcv's own C code, ``XWXd`` above all; a scalar is expanded to
``rep(nthreads, 2)``, and a non-finite value or one below 1 becomes ``max(1, length(cluster))``, which is 1
without a cluster. hgam splits the same products across a pool of its own (:mod:`hgam.engine.parallel`):
``XWXd``'s term-pair blocks with the compiled loops, and blocks of rows where hgam forms ``X'WX`` from dense
rows instead.

BLAS runs on one thread for the length of the fit, whatever ``nthreads`` is (``threadpoolctl``'s
``threadpool_limits``). Threads of its own under each of hgam's would compete for the same cores, as mgcv's
documentation of ``nthreads`` warns, and BLAS's sums depend on its number of threads. With one, the fit is the
same bit for bit at every ``nthreads``.

The BLAS cap is process-wide while it holds: other threads of the process that call BLAS during the fit
see it too. It is restored when the fit returns or raises. Without the optional extra
``hgam[threads]`` (``threadpoolctl``), ``nthreads=1`` leaves BLAS as the process set it (see the README
on ``OPENBLAS_NUM_THREADS=1``), and any other value is refused, so the argument is never accepted and
ignored.
"""

import contextlib
import importlib
import math
import numbers
from collections.abc import Iterator
from types import ModuleType

import numpy as np

from hgam.engine.parallel import worker_threads
from hgam.errors import HgamNotImplementedError, HgamValidationError

__all__ = ["blas_thread_limit", "fit_threads", "resolve_nthreads"]


def resolve_nthreads(nthreads: object, name: str = "bam(): nthreads") -> int:
    """``bam``'s ``nthreads[1]`` for a scalar argument, in ``bam``'s order: a length-1 vector is a
    scalar (``rep(nthreads, 2)``); then a non-finite value or one below 1 becomes 1, as ``bam`` sets it
    to ``max(1, length(cluster))`` with no cluster; then a whole number of at least 1 is kept.

    The two-element form ``c(n1, n2)`` (``n2`` for ``pchol`` and ``bam``'s ``nt`` vectors) is refused:
    hgam runs only the first element's work on threads, so the second would be accepted and ignored. A
    non-whole value of at least 1 is refused rather than truncated."""
    if isinstance(nthreads, (bool, str, bytes)):
        raise HgamValidationError(f"{name} must be a whole number, got {nthreads!r}.")
    if isinstance(nthreads, np.ndarray) and nthreads.ndim == 0:
        nthreads = nthreads.item()
    if hasattr(nthreads, "__len__"):
        values = list(nthreads)  # type: ignore[call-overload]
        if len(values) != 1:
            raise HgamNotImplementedError(
                f"{name}={nthreads!r}: the two-element form c(n1, n2) of mgcv's nthreads is not "
                "ported; hgam has one pool of threads, so pass a single number."
            )
        return resolve_nthreads(values[0], name)
    if isinstance(nthreads, numbers.Real) and not isinstance(nthreads, numbers.Integral):
        value = float(nthreads)
        if not math.isfinite(value) or value < 1:
            return 1
        if value.is_integer():
            nthreads = int(value)
    if not isinstance(nthreads, numbers.Integral):
        raise HgamValidationError(f"{name} must be a whole number, got {nthreads!r}.")
    return max(1, int(nthreads))


def _threadpoolctl(nthreads: int) -> ModuleType | None:
    """``threadpoolctl``, or ``None`` without it for one thread; more than one is refused then, naming the
    extra."""
    try:
        return importlib.import_module("threadpoolctl")
    except ImportError:
        if nthreads == 1:
            return None
        raise HgamNotImplementedError(
            f"{nthreads} threads need the optional extra hgam[threads] (threadpoolctl), which is "
            "not installed; without it only one thread is accepted, and BLAS keeps its own thread count."
        ) from None


@contextlib.contextmanager
def blas_thread_limit(nthreads: int) -> Iterator[None]:
    """Cap the BLAS thread pool at ``nthreads`` while the block runs, and restore it afterwards,
    also when the block raises. Without ``threadpoolctl``, ``nthreads == 1`` runs the block with BLAS
    as it is, and ``nthreads > 1`` is refused, naming the extra."""
    threadpoolctl = _threadpoolctl(nthreads)
    if threadpoolctl is None:
        yield
        return
    with threadpoolctl.threadpool_limits(limits=nthreads, user_api="blas"):
        yield


@contextlib.contextmanager
def fit_threads(nthreads: int) -> Iterator[None]:
    """Run the block on ``nthreads`` threads of hgam's own (:func:`~hgam.engine.parallel.worker_threads`),
    with BLAS on one, so the numbers are those of one thread."""
    if nthreads > 1:
        _threadpoolctl(nthreads)
    with blas_thread_limit(1), worker_threads(nthreads, _one_blas_thread):
        yield


def _one_blas_thread() -> None:
    """One BLAS thread in the calling thread. OpenBLAS built on pthreads, as in NumPy's and SciPy's wheels,
    has one setting for the process, which :func:`blas_thread_limit` has already made 1; MKL, and OpenBLAS
    built on OpenMP, have one per thread (threadpoolctl's documentation), so each worker sets its own."""
    importlib.import_module("threadpoolctl").threadpool_limits(limits=1, user_api="blas")
