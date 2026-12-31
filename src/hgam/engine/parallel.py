"""A pool of threads for the products of a discrete fit, with results that do not depend on its size.

mgcv counterpart: the OpenMP loops of ``XWXd0`` and ``diagXVXt`` (discrete.c), mgcv 1.9-4, in what they
split; hgam uses Python threads, which NumPy, SciPy and the compiled loops let run at once by releasing the
interpreter lock. The work is split into units whose arithmetic does not depend on how many threads there are
(a term pair's block, a block of rows), each unit runs on one thread with BLAS on one thread, and the caller
combines them in a fixed order. So every number is the one-thread fit's, bit for bit.

:func:`worker_threads` opens the pool for the length of a fit or a prediction; :func:`ordered_map` runs work
on it, or in the calling thread when none is open.
"""

import contextlib
import contextvars
from collections import deque
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import Future, ThreadPoolExecutor

__all__ = ["ordered_map", "pool_size", "worker_threads"]

_POOL: contextvars.ContextVar[tuple[ThreadPoolExecutor, int] | None] = contextvars.ContextVar(
    "hgam_pool", default=None
)


@contextlib.contextmanager
def worker_threads(n: int, initializer: Callable[[], None] | None = None) -> Iterator[None]:
    """Run the block with ``n`` worker threads for :func:`ordered_map`; ``n`` of 1 opens no pool.
    ``initializer`` runs once in each worker, before its first unit of work."""
    if n <= 1:
        yield
        return
    with ThreadPoolExecutor(n, thread_name_prefix="hgam", initializer=initializer) as pool:
        token = _POOL.set((pool, n))
        try:
            yield
        finally:
            _POOL.reset(token)


def pool_size() -> int:
    """The number of worker threads open here (1 without a pool)."""
    pool = _POOL.get()
    return 1 if pool is None else pool[1]


def ordered_map[T, R](work: Callable[[T], R], items: Iterable[T], ahead: int = 2) -> Iterator[R]:
    """``work(item)`` for each item, in the order of ``items``. With a pool open the calls run on it, at most
    ``ahead`` per thread submitted and not yet taken, so the results waiting for their turn stay few."""
    pool = _POOL.get()
    if pool is None:
        yield from map(work, items)
        return
    executor, n = pool
    waiting: deque[Future[R]] = deque()
    try:
        for item in items:
            waiting.append(executor.submit(work, item))
            if len(waiting) >= ahead * n:
                yield waiting.popleft().result()
        while waiting:
            yield waiting.popleft().result()
    finally:
        for future in waiting:
            future.cancel()
