"""Compiled O(n) loops for :func:`~hgam.engine.discrete_ops.xwxd` and :func:`~hgam.engine.discrete_ops.xwyd`.

Needs Numba, hgam's optional extra ``fast`` (``pip install hgam[fast]``); never a core dependency (Jonathan's
decision on PR #93, Q1 (c)). Importing this module without Numba raises ``ImportError``, and
:mod:`hgam.engine.discrete_ops` then keeps its NumPy loops.

mgcv counterparts, mgcv 1.9-4 (discrete.c): ``XWXijs``'s accumulation of the weight matrix ``Wbar`` over
the data rows (its diagonal ``wb`` when ``i == j``, dense when ``n > m_i m_j``, else ``indReduce``'s sparse
sum and product), and ``singleXty`` / ``tensorXty``'s sums over the rows taking each unique row. mgcv's C
makes one pass over the rows per sub-block ``(r, c)`` of a tensor term pair; here one pass accumulates every
sub-block of the pair at once, which changes only the order of independent sums. The BLAS products and the
branch rules stay in :func:`~hgam.engine.discrete_ops._xwx_ij`. Measured in ``benchmarks/xwx_kernel.py``
(finding 0003, "a compiled ``XWXd`` kernel, measured").

Every kernel takes C-contiguous arrays: integer indices (``np.intp``), float64 weights and lead columns.
``nogil=True`` so a later slice can run term pairs on threads, as ``XWXd0`` does under OpenMP.
"""

import numpy as np
from numba import njit

__all__ = ["acc_dense", "acc_diag", "acc_sparse", "acc_xty", "sparse_mult"]


@njit(cache=True, nogil=True)
def acc_diag(K, w, L, m):
    """mgcv counterpart: ``XWXijs``'s ``i == j`` branch (discrete.c, mgcv 1.9-4), its ``wb`` accumulation.

    ``out[a, r, c]`` is the sum of ``w L[:, r] L[:, c]`` over the data rows with ``K == a``, for ``r <= c``
    (the rest is left zero; the block is symmetric). ``L`` (n by rt) holds the term's lead columns ``dX``."""
    n, rt = L.shape
    out = np.zeros((m, rt, rt))
    for q in range(n):
        a = K[q]
        for r in range(rt):
            wr = w[q] * L[q, r]
            for c in range(r, rt):
                out[a, r, c] += wr * L[q, c]
    return out


@njit(cache=True, nogil=True)
def acc_dense(Ki, Kj, w, Li, Lj, mi, mj):
    """mgcv counterpart: ``XWXijs``'s dense ``Wbar`` accumulation, ``n > m_i m_j`` (discrete.c, mgcv 1.9-4).

    ``out[a, b, r, c]`` is the sum of ``w Li[:, r] Lj[:, c]`` over the data rows with ``Ki == a`` and
    ``Kj == b``: sub-block ``(r, c)``'s ``Wbar``."""
    n, rt = Li.shape
    ct = Lj.shape[1]
    out = np.zeros((mi, mj, rt, ct))
    for q in range(n):
        a, b = Ki[q], Kj[q]
        for r in range(rt):
            wr = w[q] * Li[q, r]
            for c in range(ct):
                out[a, b, r, c] += wr * Lj[q, c]
    return out


@njit(cache=True, nogil=True)
def acc_sparse(inverse, w, Li, Lj, npairs):
    """mgcv counterpart: ``indReduce``'s accumulation (discrete.c, mgcv 1.9-4).

    ``out[e, r, c]`` is the sum of ``w Li[:, r] Lj[:, c]`` over the data rows whose index pair is unique
    pair ``e`` (``inverse``), so ``Wbar`` is held on its non-zero entries only."""
    n, rt = Li.shape
    ct = Lj.shape[1]
    out = np.zeros((npairs, rt, ct))
    for q in range(n):
        e = inverse[q]
        for r in range(rt):
            wr = w[q] * Li[q, r]
            for c in range(ct):
                out[e, r, c] += wr * Lj[q, c]
    return out


@njit(cache=True, nogil=True)
def sparse_mult(rows, cols, vals, X, m):
    """mgcv counterpart: ``indReduce``'s product (discrete.c, mgcv 1.9-4): ``Wbar X`` with ``Wbar``'s
    non-zero entries ``vals`` at ``(rows[e], cols[e])`` and ``m`` rows."""
    p = X.shape[1]
    out = np.zeros((m, p))
    for e in range(vals.size):
        a, b, v = rows[e], cols[e], vals[e]
        for t in range(p):
            out[a, t] += v * X[b, t]
    return out


@njit(cache=True, nogil=True)
def acc_xty(K, wy, L, m):
    """mgcv counterpart: ``singleXty`` / ``tensorXty``'s sums (discrete.c, mgcv 1.9-4).

    ``out[a, r]`` is the sum of ``wy L[:, r]`` over the data rows with ``K == a``, every lead column ``r``
    of the term in one pass."""
    n, rt = L.shape
    out = np.zeros((m, rt))
    for q in range(n):
        a = K[q]
        for r in range(rt):
            out[a, r] += wy[q] * L[q, r]
    return out
