"""Compiled loops for :func:`~hgam.engine.discrete_ops.xwxd` and :func:`~hgam.engine.discrete_ops.xwyd`.

mgcv counterpart: the O(n) accumulations of ``XWXijs``, ``indReduce``, ``singleXty`` and ``tensorXty``
(discrete.c, mgcv 1.9-4), compiled. A departure from the C's loop structure: ``XWXd0`` calls ``XWXijs`` once
per sub-block ``r, c`` of a term pair, one pass over the rows each; these loops make one pass per term pair
and accumulate ``Wbar`` for all ``rt x ct`` sub-blocks together. Each entry is still summed over the rows in
data order, so the result is the same; the accumulators are ``rt x ct`` times the C's per-sub-block
workspace. The branches, the ``rfac`` / ``alpha`` cost rules and the BLAS products stay in
:func:`~hgam.engine.discrete_ops._xwx_ij`.

Each loop sums over the data rows in data order with the same products as the NumPy path (``np.bincount``
sums in that order too), so the two agree to rounding of the BLAS products only.

Needs Numba, the optional extra ``fast`` (``pip install hgam[fast]``). Without it :data:`AVAILABLE` is
``False`` and :mod:`hgam.engine.discrete_ops` keeps its NumPy loops. The loops release the interpreter lock
(``nogil``), so :func:`~hgam.engine.discrete_ops.xwxd` can run several term pairs at once on a pool of
threads, as ``XWXd0``'s OpenMP loop does; none of them is split across threads itself.
"""

import numpy as np

try:
    from numba import njit
except ImportError:  # the optional extra "fast" is not installed
    AVAILABLE = False
else:
    AVAILABLE = True

__all__ = ["AVAILABLE", "acc_dense", "acc_diag", "acc_sparse", "acc_xty", "sparse_mult"]


def _acc_diag(K: np.ndarray, w: np.ndarray, L: np.ndarray, m: int) -> np.ndarray:
    """mgcv counterpart: ``XWXijs``'s ``i == j`` accumulation (discrete.c), mgcv 1.9-4.

    The diagonal ``Wbar`` of every sub-block ``r <= c`` of a term with itself, in one pass:
    ``out[a, r, c]`` is the sum of ``w L[:, r] L[:, c]`` over the rows indexed ``a`` by ``K``. ``L`` holds
    the term's lead columns (``dX``; a column of ones for a single-matrix term)."""
    n, rt = L.shape
    out = np.zeros((m, rt, rt))
    for q in range(n):
        a = K[q]
        for r in range(rt):
            wr = w[q] * L[q, r]
            for c in range(r, rt):
                out[a, r, c] += wr * L[q, c]
    return out


def _acc_dense(
    Ki: np.ndarray, Kj: np.ndarray, w: np.ndarray, Li: np.ndarray, Lj: np.ndarray, mim: int, mjm: int
) -> np.ndarray:
    """mgcv counterpart: ``XWXijs``'s dense ``Wbar`` accumulation (``n > m_i m_j``; discrete.c), mgcv 1.9-4.

    ``out[a, b, r, c]`` is the sum of ``w Li[:, r] Lj[:, c]`` over the rows indexed ``a`` by ``Ki`` and ``b``
    by ``Kj``: every sub-block's ``Wbar`` in one pass."""
    n, rt = Li.shape
    ct = Lj.shape[1]
    out = np.zeros((mim, mjm, rt, ct))
    for q in range(n):
        a, b = Ki[q], Kj[q]
        for r in range(rt):
            wr = w[q] * Li[q, r]
            for c in range(ct):
                out[a, b, r, c] += wr * Lj[q, c]
    return out


def _acc_sparse(inv: np.ndarray, w: np.ndarray, Li: np.ndarray, Lj: np.ndarray, npairs: int) -> np.ndarray:
    """mgcv counterpart: ``indReduce``'s sum (discrete.c), mgcv 1.9-4, for every sub-block at once.

    ``out[e, r, c]`` is the sum of ``w Li[:, r] Lj[:, c]`` over the rows whose index pair is unique pair
    ``e`` (``inv``): ``Wbar`` on its non-zero entries."""
    n, rt = Li.shape
    ct = Lj.shape[1]
    out = np.zeros((npairs, rt, ct))
    for q in range(n):
        e = inv[q]
        for r in range(rt):
            wr = w[q] * Li[q, r]
            for c in range(ct):
                out[e, r, c] += wr * Lj[q, c]
    return out


def _sparse_mult(rows: np.ndarray, cols: np.ndarray, vals: np.ndarray, Xo: np.ndarray, m: int) -> np.ndarray:
    """mgcv counterpart: ``indReduce``'s product (discrete.c), mgcv 1.9-4.

    ``Wbar Xo`` with ``Wbar`` (``m`` rows) given on its unique entries ``(rows[e], cols[e])``, entries in
    row order."""
    out = np.zeros((m, Xo.shape[1]))
    for e in range(vals.size):
        a, b, v = rows[e], cols[e], vals[e]
        for t in range(Xo.shape[1]):
            out[a, t] += v * Xo[b, t]
    return out


def _acc_xty(K: np.ndarray, wy: np.ndarray, L: np.ndarray, m: int) -> np.ndarray:
    """mgcv counterpart: ``singleXty`` / ``tensorXty``'s sums (discrete.c), mgcv 1.9-4.

    ``out[a, r]`` is the sum of ``wy L[:, r]`` over the rows indexed ``a`` by ``K``, for every lead column
    ``r`` of a term in one pass."""
    n, rt = L.shape
    out = np.zeros((m, rt))
    for q in range(n):
        a = K[q]
        for r in range(rt):
            out[a, r] += wy[q] * L[q, r]
    return out


if AVAILABLE:
    acc_diag = njit(cache=True, nogil=True)(_acc_diag)
    acc_dense = njit(cache=True, nogil=True)(_acc_dense)
    acc_sparse = njit(cache=True, nogil=True)(_acc_sparse)
    sparse_mult = njit(cache=True, nogil=True)(_sparse_mult)
    acc_xty = njit(cache=True, nogil=True)(_acc_xty)
else:  # the plain Python loops; never called by discrete_ops without Numba (too slow), kept for tests
    acc_diag, acc_dense, acc_sparse, sparse_mult, acc_xty = (
        _acc_diag,
        _acc_dense,
        _acc_sparse,
        _sparse_mult,
        _acc_xty,
    )
