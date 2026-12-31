"""Products with the compact design of a discrete ``bam`` fit, without forming the n-row model matrix.

``bam(discrete = TRUE)`` stores its design as a list of marginal model matrices ``Xd``, each with one row per
unique (binned) covariate value, and an integer index matrix ``kd`` with one row per data row: row ``i`` of a
single-matrix term is ``Xd[[ts]][kd[i, ks[ts, 1]], ]``, and a tensor term's row is the row-wise Kronecker
product of its ``dt`` marginals' indexed rows, mapped through the term's identifiability constraint. ``by``
variables enter as a one-column marginal in front of the term's own.

mgcv counterparts, mgcv 1.9-4: ``Xbd`` (misc.r) over ``Xbd``, ``singleXb``, ``tensorXb``, ``tensorXj``
and ``Zb`` (discrete.c); ``XWXd`` (misc.r) over ``XWXd0``, ``XWXd1``, ``XWXijs``, ``indReduce`` and ``Ztb``;
``XWyd`` (misc.r) over ``XWyd``, ``singleXty`` and ``tensorXty``; ``diagXVXd`` (misc.r, through
``workXVXd``) over ``diagXVXt``. The C loops are NumPy array operations in
the same order: ``dgemv`` / ``dgemm`` are ``@``, the per-row gathers are fancy indexing, the per-row
scatter-adds are ``np.bincount``, and ``indReduce``'s hash-table accumulation of the sparse weight matrix is
a sum over each data row's unique index pair, found once per design by ``np.unique`` (CSR order).
``XWXd0``'s OpenMP loop over blocks, costliest first, is ported for the compiled loops, over term pairs, on
the pool of :mod:`hgam.engine.parallel`; the other loops run on one thread. It changes only the order the
blocks are computed in.

With Numba installed (the optional extra ``fast``), ``xwxd`` and ``xwyd`` run the O(n) accumulations as
compiled loops, one pass per term pair where the C makes one per sub-block (:mod:`hgam.engine._xwxd_numba`;
a departure in loop structure, not in result). The branches and BLAS products are unchanged, and the result
is the NumPy path's up to the rounding of those products.

Indices here are 0-based: ``k``, ``ts`` and ``lt`` are mgcv's minus one, ``ks`` is mgcv's ``ks - 1`` (so each
row is a half-open column range of ``k``), and ``drop`` and ``lpip`` hold 0-based coefficient positions.
"""

import hashlib
import threading
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from hgam.engine import _xwxd_numba
from hgam.engine.parallel import ordered_map, pool_size
from hgam.errors import HgamNotImplementedError, HgamValidationError

# The compiled loops, or None for the NumPy ones. Tests set it to None to hold the two paths to each other.
_KERNEL = _xwxd_numba if _xwxd_numba.AVAILABLE else None

__all__ = ["diagxvxd", "single_xb", "tensor_xb", "xbd", "xwxd", "xwyd", "zb", "ztb"]


def zb(b0: np.ndarray, v: np.ndarray, qc: int, p: int) -> np.ndarray:
    """mgcv counterpart: ``Zb`` (discrete.c), mgcv 1.9-4.

    ``Z b0`` for a tensor term's constraint null space ``Z`` (``p`` rows, the term's unconstrained width).
    ``qc > 0``: ``Z`` is ``I - v v'`` without its first column, so ``Z b0 = (I - v v') (0, b0')'``.
    ``qc < 0``: ``Z`` is a Kronecker product of sum-to-zero contrasts and a final identity, with
    ``v = (M, d_1, ..., d_M, n_constraints)``; each contrast in turn appends minus the row sums of ``b0``
    laid out ``(d_j - 1)`` columns wide, and the final pass reorders by the identity's dimension.
    ``qc == 0``: no constraint, ``b0`` is returned.
    """
    b0 = np.asarray(b0, dtype=np.float64)
    if qc > 0:
        x = float(v[1:] @ b0)  # v'(0, b0')'
        return np.concatenate(([0.0], b0)) - v * x  # (I - vv')(0, b0')'
    if qc < 0:
        n_con = round(float(v[0]))
        dims = [round(float(v[i + 1])) for i in range(n_con)]
        pp = p  # the dimension of the final identity
        for mk in dims:
            pp //= mk
        b = b0
        for step in range(n_con + 1):
            mk = dims[step] - 1 if step < n_con else pp
            p0m = b.size // mk
            B = b.reshape(mk, p0m).T  # B[i, j] = b[j * p0m + i]
            if step < n_con:
                B = np.column_stack([B, -B.sum(axis=1)])
            b = B.reshape(-1)  # written row by row, as the C loop writes w1
        return b
    return b0


INDEX_DTYPES = (np.dtype(np.int32), np.dtype(np.intp))
"""The dtypes the index matrix ``k`` is used in as it comes. ``discrete_index`` stores ``k`` as int32 when its
values fit (mgcv's ``kd`` is an R integer matrix, 32 bits), half the bytes of ``intp``."""


def _index_matrix(k: np.ndarray) -> np.ndarray:
    """``k`` as it comes when its dtype is in :data:`INDEX_DTYPES`, so no n-row copy is made per call
    (the fit's memory at 10^7, finding 0003); any other dtype is converted to ``intp``, as before.
    Indexing gives the same rows either way."""
    k = np.asarray(k)
    return k if k.dtype in INDEX_DTYPES else k.astype(np.intp)


def single_xb(X: np.ndarray, beta: np.ndarray, k: np.ndarray, kstart: int, kstop: int) -> np.ndarray:
    """mgcv counterpart: ``singleXb`` (discrete.c), mgcv 1.9-4.

    ``X beta`` for a single-matrix term: ``work = X beta`` over the ``m`` unique rows (``dgemv``), then each
    data row gathers ``work`` at its index, summed over the index columns ``kstart`` to ``kstop - 1``.
    """
    work = X @ beta
    f = work[k[:, kstart]].copy()
    for j in range(kstart + 1, kstop):
        f += work[k[:, j]]
    return f


# Rows formed at a time by tensor_xb.
_XB_ROWS = 8192


def tensor_xb(
    Xs: Sequence[np.ndarray],
    beta: np.ndarray,
    k: np.ndarray,
    kstart: Sequence[int],
    v: np.ndarray,
    qc: int,
) -> np.ndarray:
    """mgcv counterpart: ``tensorXb`` with ``tensorXj`` (discrete.c), mgcv 1.9-4.

    ``X beta`` for a tensor term of marginals ``Xs`` (``dt`` of them, each ``m_l`` by ``p_l``), one index
    column each (``kstart[l]``). ``beta`` is mapped to the unconstrained parameterisation by :func:`zb` and
    reshaped to the ``p_d`` by ``prod(p_1..p_{d-1})`` matrix ``B`` (``vec(B) = beta``, the last marginal
    fastest); ``C = X_d B`` (``dgemm``), and each data row sums, over the truncated product's columns ``i``,
    ``C`` at its last-marginal index times the product of the other marginals at theirs (``tensorXj``, first
    marginal slowest).

    The rows are taken a block at a time, where the C makes each pass over all ``n``: the work vectors then
    stay in cache. Each row's sum is formed in the same order, so the blocks do not change it.
    """
    p = [M.shape[1] for M in Xs]
    pb = int(np.prod(p[:-1]))
    pd = p[-1]
    b = zb(beta, v, qc, pb * pd) if qc != 0 else beta
    C = np.ascontiguousarray((Xs[-1] @ b.reshape(pb, pd).T).T)  # pb by md, a row for each column of mgcv's C
    lead = [np.ascontiguousarray(M.T) for M in Xs[:-1]]
    n = k.shape[0]
    f = np.zeros(n, dtype=np.float64)
    work = np.empty(_XB_ROWS)
    for start in range(0, n, _XB_ROWS):
        fb = f[start : start + _XB_ROWS]
        rows = [k[start : start + _XB_ROWS, c].astype(np.intp) for c in kstart]
        wb = work[: fb.size]
        for i in range(pb):
            wb.fill(1.0)
            q, jp = pb, i
            for ell, M in enumerate(lead):
                q //= p[ell]
                col, jp = divmod(jp, q)
                wb *= M[col].take(rows[ell])
            wb *= C[i].take(rows[-1])
            fb += wb
    return f


def _term_width(pt: int, qc: int, v: np.ndarray) -> int:
    """The number of coefficients a term carries: ``Xbd``'s ``tps`` increments (discrete.c)."""
    if qc == 0:
        return pt
    if qc > 0:
        return pt - 1
    n_con = round(float(v[0]))
    return pt - round(float(v[n_con + 1]))


def xbd(
    X: Sequence[np.ndarray],
    beta: np.ndarray,
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    v: Sequence[np.ndarray],
    qc: Sequence[int],
    drop: Sequence[int] | None = None,
    lt: Sequence[int] | None = None,
    lpip: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """mgcv counterpart: ``Xbd`` (misc.r) and ``Xbd`` (discrete.c), mgcv 1.9-4.

    ``X beta`` for the compact design of a discrete fit, with ``n = k.shape[0]`` rows. ``X`` is the list of
    marginal matrices (``Xd``), ``k`` the n by ``nk`` index matrix (``kd``), ``ks`` the ``len(X)`` by 2 index
    column range of each marginal, ``ts`` and ``dt`` each term's first marginal and number of marginals, ``v``
    and ``qc`` each term's constraint (:func:`zb`). ``beta`` is a vector or a matrix with one column per
    product.

    As in misc.r: ``drop`` (coefficient positions of the full design that carry no coefficient) gets zeros
    inserted into ``beta``; ``lt`` (default every term) selects the terms to include, and ``lpip`` (mgcv's
    ``attr(Xd, "lpip")``, each term's coefficient positions), when given, re-orders and truncates ``beta`` to
    the selected terms in ``lt``'s order. Without ``lpip``, ``beta`` must already be laid out that way, as the
    C code assumes.

    Refused: sparse marginals (``sXbd``), and a marginal with more than one index column (mgcv's summation
    convention for matrix arguments).
    """
    for M in X:
        if not isinstance(M, np.ndarray):
            raise HgamNotImplementedError(
                f"xbd(): marginal matrices must be dense NumPy arrays; got {type(M).__name__}. Sparse "
                "marginals (mgcv's sXbd, for dgCMatrix Xd) are not ported."
            )
    Xs = [np.asarray(M, dtype=np.float64) for M in X]
    k = _index_matrix(k)
    ks = np.asarray(ks, dtype=np.intp).reshape(len(Xs), 2)
    if np.any(ks[:, 1] - ks[:, 0] != 1):
        raise HgamNotImplementedError(
            "xbd(): a marginal with more than one index column (ks[:, 1] - ks[:, 0] > 1, mgcv's summation "
            "convention for matrix arguments) is not ported."
        )
    nt = len(ts)
    if not (len(dt) == len(qc) == len(v) == nt):
        raise HgamValidationError("xbd(): ts, dt, v and qc must each have one entry per term.")
    vs = [np.asarray(vi, dtype=np.float64).reshape(-1) for vi in v]
    pt = [int(np.prod([Xs[ts[i] + j].shape[1] for j in range(dt[i])])) for i in range(nt)]
    width = [_term_width(pt[i], int(qc[i]), vs[i]) for i in range(nt)]

    b = np.asarray(beta, dtype=np.float64)
    matrix = b.ndim == 2
    if not matrix:
        b = b.reshape(-1, 1)
    if drop is not None and len(drop) > 0:
        drop_idx = np.asarray(drop, dtype=np.intp)
        full = np.zeros((b.shape[0] + drop_idx.size, b.shape[1]), dtype=np.float64)
        keep = np.ones(full.shape[0], dtype=bool)
        keep[drop_idx] = False
        full[keep] = b
        b = full
    if lpip is not None and b.shape[0] != sum(width):
        raise HgamValidationError(
            f"xbd(): beta has {b.shape[0]} rows after drop, but the terms carry {sum(width)} coefficients."
        )
    terms = list(range(nt)) if lt is None else [int(i) for i in lt]
    if any(i < 0 or i >= nt for i in terms):
        raise HgamValidationError(f"xbd(): lt holds a term index outside 0..{nt - 1}: {terms}.")
    if not terms:
        raise HgamValidationError("xbd(): lt selects no term.")
    if lpip is not None:
        b = b[np.concatenate([np.asarray(lpip[i], dtype=np.intp) for i in terms])]
    need = sum(width[i] for i in terms)
    if b.shape[0] != need:
        raise HgamValidationError(
            f"xbd(): beta has {b.shape[0]} rows for the selected terms, which carry {need} coefficients."
        )

    n = k.shape[0]
    f = np.zeros((n, b.shape[1]), dtype=np.float64)
    for c in range(b.shape[1]):
        start = 0
        for i in terms:
            bi = b[start : start + width[i], c]
            start += width[i]
            first = ts[i]
            if dt[i] == 1:
                f[:, c] += single_xb(Xs[first], bi, k, int(ks[first, 0]), int(ks[first, 1]))
            else:
                margins = range(first, first + dt[i])
                f[:, c] += tensor_xb(
                    [Xs[q] for q in margins], bi, k, [int(ks[q, 0]) for q in margins], vs[i], int(qc[i])
                )
    return f if matrix else f[:, 0]


def diagxvxd(
    X: Sequence[np.ndarray],
    V: np.ndarray,
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    v: Sequence[np.ndarray],
    qc: Sequence[int],
    drop: Sequence[int] | None = None,
    lt: Sequence[int] | None = None,
    rt: Sequence[int] | None = None,
    lpip: Sequence[Sequence[int]] | None = None,
) -> np.ndarray:
    """mgcv counterpart: ``diagXVXd`` and ``workXVXd`` (misc.r, dense marginals) over ``diagXVXt``
    (discrete.c), mgcv 1.9-4.

    ``diag(X_lt V X_rt')`` for the compact design of a discrete fit (arguments as :func:`xbd`), with one entry
    per row of ``k``: the variances of the linear predictor when ``V`` is the coefficient covariance and every
    term is selected, without the n-row model matrix. ``lt`` and ``rt`` select the terms on each side; as in
    ``workXVXd``, both default to every term and one given alone stands for both.

    As in misc.r: ``drop`` pads ``V`` with zero rows and columns at those positions of the full design, and
    ``lpip``, when given, re-orders and truncates ``V`` to rows ``lpip[lt]`` and columns ``lpip[rt]``. Without
    ``lpip``, ``V`` must already be laid out that way, as the C code assumes.

    As ``diagXVXt`` with one thread: for each column ``kk`` of ``V``, ``XV[:, kk]`` is :func:`xbd` of that
    column over ``lt`` and ``X[:, kk]`` is :func:`xbd` of the unit vector over ``rt``, and the result
    accumulates their element-wise product, column by column in order. The OpenMP split of ``V``'s columns
    is not ported (it changes only the order the columns are summed in). The result is not clipped:
    ``predict.bamd`` takes ``sqrt`` of it as it is.

    Refused as :func:`xbd` refuses: sparse marginals (``sdiagXVXt``) and a marginal with more than one index
    column.
    """
    nt = len(ts)
    every = list(range(nt))
    if lt is None and rt is None:
        lt_t, rt_t = every, every
    else:
        lt_t = [int(i) for i in (lt if lt is not None else rt or [])]
        rt_t = [int(i) for i in (rt if rt is not None else lt or [])]
    for name, sel in (("lt", lt_t), ("rt", rt_t)):
        if not sel or any(i < 0 or i >= nt for i in sel):
            raise HgamValidationError(f"diagxvxd(): {name} must select terms in 0..{nt - 1}; got {sel}.")
    Vm = np.asarray(V, dtype=np.float64)
    if Vm.ndim != 2:
        raise HgamValidationError(f"diagxvxd(): V must be a matrix; got {Vm.ndim} dimensions.")
    if drop is not None and len(drop) > 0:
        if Vm.shape[0] != Vm.shape[1]:
            raise HgamValidationError(f"diagxvxd(): V must be square to pad it at drop; got {Vm.shape}.")
        drop_idx = np.asarray(drop, dtype=np.intp)
        pv = Vm.shape[1] + drop_idx.size
        keep = np.setdiff1d(np.arange(pv), drop_idx)
        if keep.size != Vm.shape[1]:
            raise HgamValidationError("diagxvxd(): drop holds a repeated or out-of-range position.")
        V0 = np.zeros((pv, pv), dtype=np.float64)
        V0[np.ix_(keep, keep)] = Vm
        Vm = V0
    if lpip is not None:
        full = int(sum(len(ix) for ix in lpip))
        if Vm.shape != (full, full):
            raise HgamValidationError(
                f"diagxvxd(): V is {Vm.shape} after drop, but the terms carry {full} coefficients."
            )
        lpi = np.concatenate([np.asarray(lpip[i], dtype=np.intp) for i in lt_t])
        rpi = np.concatenate([np.asarray(lpip[i], dtype=np.intp) for i in rt_t])
        Vm = Vm[np.ix_(lpi, rpi)]
    n = _index_matrix(k).shape[0]
    diag = np.zeros(n, dtype=np.float64)
    e = np.zeros(Vm.shape[1], dtype=np.float64)
    for kk in range(Vm.shape[1]):
        xv = xbd(X, Vm[:, kk], k, ks, ts, dt, v, qc, lt=lt_t)  # XV[:, kk]
        e[kk] = 1.0
        if kk > 0:
            e[kk - 1] = 0.0
        xi = xbd(X, e, k, ks, ts, dt, v, qc, lt=rt_t)  # X[:, kk]
        diag += xi * xv
    return diag


def ztb(b0: np.ndarray, v: np.ndarray, qc: int, p: int) -> np.ndarray:
    """mgcv counterpart: ``Ztb`` (discrete.c), mgcv 1.9-4.

    ``Z' b0`` for a term's constraint null space ``Z`` (``p`` rows), the transpose of :func:`zb`, applied down
    the first axis of ``b0`` (a ``p``-vector, or a ``p`` by ``q`` matrix whose columns are mapped in turn, as
    ``XWXd0`` calls ``Ztb`` column by column). ``qc > 0``: ``(I - v v') b0`` without its first row.
    ``qc < 0``: for each sum-to-zero contrast of dimension ``d`` in turn, ``b0`` is laid out ``d`` rows by
    ``p / d``, the last row is subtracted from the others and dropped, and the result is written column by
    column; the final pass, by the identity's dimension, only reorders. ``qc == 0``: ``b0`` is returned.
    """
    b0 = np.asarray(b0, dtype=np.float64)
    if qc > 0:
        x = v @ b0  # b0'v
        return b0[1:] - np.multiply.outer(v[1:], x)
    if qc < 0:
        n_con = round(float(v[0]))
        dims = [round(float(v[i + 1])) for i in range(n_con)]
        pp = p
        for mk in dims:
            pp //= mk
        rest = b0.shape[1:]
        w0 = b0[:p]
        k1 = p
        for step in range(n_con + 1):
            mk, mk1 = (dims[step], dims[step] - 1) if step < n_con else (pp, pp)
            p1m = k1 // mk
            W = w0[:k1].reshape(mk, p1m, *rest)  # W[j, i] = w0[i + j * p1m]
            if step < n_con:
                W = W[:mk1] - W[mk - 1]
            w0 = np.swapaxes(W, 0, 1).reshape(p1m * mk1, *rest)  # w1[i * mk1 + j]
            if step < n_con:
                k1 -= p1m
        return w0
    return b0


def _check_compact(
    fn: str,
    X: Sequence[np.ndarray],
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    v: Sequence[np.ndarray],
    qc: Sequence[int],
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, list[np.ndarray], list[int], list[int]]:
    """The checks ``xbd`` makes, shared: dense marginals, one index column each, one entry per term."""
    for M in X:
        if not isinstance(M, np.ndarray):
            raise HgamNotImplementedError(
                f"{fn}(): marginal matrices must be dense NumPy arrays; got {type(M).__name__}. Sparse "
                "marginals (mgcv's sXWXd / sXyd, for dgCMatrix Xd) are not ported."
            )
    Xs = [np.asarray(M, dtype=np.float64) for M in X]
    k = _index_matrix(k)
    ks = np.asarray(ks, dtype=np.intp).reshape(len(Xs), 2)
    if np.any(ks[:, 1] - ks[:, 0] != 1):
        raise HgamNotImplementedError(
            f"{fn}(): a marginal with more than one index column (ks[:, 1] - ks[:, 0] > 1, mgcv's summation "
            "convention for matrix arguments) is not ported."
        )
    nt = len(ts)
    if not (len(dt) == len(qc) == len(v) == nt):
        raise HgamValidationError(f"{fn}(): ts, dt, v and qc must each have one entry per term.")
    vs = [np.asarray(vi, dtype=np.float64).reshape(-1) for vi in v]
    pt = [int(np.prod([Xs[ts[i] + j].shape[1] for j in range(dt[i])])) for i in range(nt)]
    width = [_term_width(pt[i], int(qc[i]), vs[i]) for i in range(nt)]
    return Xs, k, ks, vs, pt, width


def _terms(fn: str, name: str, sel: Sequence[int], nt: int) -> list[int]:
    terms = [int(i) for i in sel]
    if not terms:
        raise HgamValidationError(f"{fn}(): {name} selects no term.")
    if any(i < 0 or i >= nt for i in terms):
        raise HgamValidationError(f"{fn}(): {name} holds a term index outside 0..{nt - 1}: {terms}.")
    return terms


def _lead_columns(
    Xs: list[np.ndarray], k: np.ndarray, ks: np.ndarray, first: int, d: int
) -> list[np.ndarray]:
    """The n-vectors ``dX[:, r]``: column ``r`` of the row tensor product of a term's first ``d - 1``
    marginals, at the data rows (``tensorXj`` on a vector of ones, first marginal slowest)."""
    p = [Xs[first + ell].shape[1] for ell in range(d - 1)]
    pb = int(np.prod(p))
    out = []
    for r in range(pb):
        work = np.ones(k.shape[0], dtype=np.float64)
        q, jp = pb, r
        for ell in range(d - 1):
            q //= p[ell]
            col, jp = divmod(jp, q)
            work *= Xs[first + ell][k[:, ks[first + ell, 0]], col]
        out.append(work)
    return out


@dataclass(frozen=True)
class _PairIndex:
    """The sparsity of ``Wbar`` for one pair of index columns: the data rows' unique ``(a, b)`` index pairs,
    sorted by ``a`` then ``b`` (CSR order), each data row's pair (``inverse``), and the start of each
    non-empty row ``a`` among the pairs. It depends on ``k`` only, so it is built once per design."""

    inverse: np.ndarray
    cols: np.ndarray
    rows: np.ndarray
    starts: np.ndarray
    entry_rows: np.ndarray  # each unique pair's a, for the compiled indReduce product


def _pair_index(ka: np.ndarray, kb: np.ndarray, mb: int) -> _PairIndex:
    key = ka.astype(np.int64) * mb + kb
    uniq, inverse = np.unique(key, return_inverse=True)
    a, b = np.divmod(uniq, mb)
    rows, starts = np.unique(a, return_index=True)
    return _PairIndex(
        inverse=inverse.reshape(-1).astype(np.intp),
        cols=b.astype(np.intp),
        rows=rows,
        starts=starts,
        entry_rows=a.astype(np.intp),
    )


def _sparse_product(pair: _PairIndex, wr: np.ndarray, X_other: np.ndarray, m: int) -> np.ndarray:
    """``Wbar X_other`` with ``Wbar`` (``m`` rows) accumulated on ``pair``'s structure: ``indReduce``'s
    hash-table sum, then its product over the unique entries only."""
    vals = np.bincount(pair.inverse, weights=wr, minlength=pair.cols.size)
    out = np.zeros((m, X_other.shape[1]), dtype=np.float64)
    out[pair.rows] = np.add.reduceat(vals[:, None] * X_other[pair.cols], pair.starts, axis=0)
    return out


_CACHE_K = "k"
_CACHE_K_REF = "k_ref"


def _frozen(k: np.ndarray) -> bool:
    """``k`` owns its data and is read-only, so its values cannot change while it is referenced."""
    return not k.flags.writeable and k.flags.owndata


def _check_cache(fn: str, cache: dict, k: np.ndarray) -> None:
    """Tie ``cache`` to the ``k`` it is filled on: its shape and a digest of its values, stored under
    ``"k"`` on first use. A later call with another ``k`` is refused.

    The digest costs time in proportion to ``n`` on every call, so a read-only ``k`` that owns its data (as
    :class:`~hgam.frontend.discrete_design.CompactDesign` passes) is stamped once: the cache keeps a
    reference to it, and a later call with that same object skips the digest. Any other array is checked in
    full (PR #96, Q1)."""
    if cache.get(_CACHE_K_REF) is k and _frozen(k):
        return
    stamp = (k.shape, hashlib.blake2b(np.ascontiguousarray(k).tobytes(), digest_size=16).hexdigest())
    seen = cache.setdefault(_CACHE_K, stamp)
    if seen != stamp:
        raise HgamValidationError(
            f"{fn}(): cache was filled on another index matrix k (shape {seen[0]}, now {stamp[0]}); "
            "pass a fresh dict for each k."
        )
    if _frozen(k):
        cache[_CACHE_K_REF] = k


def _xwx_ij(
    Xs: list[np.ndarray],
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    w: np.ndarray,
    i: int,
    j: int,
    leads: dict[int, list[np.ndarray]],
    cache: dict[tuple[int, int], _PairIndex],
) -> np.ndarray:
    """mgcv counterpart: ``XWXijs`` (discrete.c), mgcv 1.9-4, over every sub-block ``r, c`` of the term pair.

    The unconstrained block ``X_i' W X_j`` (``pt_i`` by ``pt_j``). For a tensor term, sub-block ``r`` is the
    final marginal's columns times column ``r`` of the row tensor product of the others (``dXi``), so
    sub-block ``r, c`` is ``Xim' Wbar Xjm`` with ``Wbar[a, b]`` the sum of ``w dXi[:, r] dXj[:, c]`` over the
    data rows indexed ``a`` by term i's final marginal and ``b`` by term j's. Branches as in the C:

    - both terms single matrices stored with ``n`` rows: ``Xi[ki]' W Xj[kj]`` directly;
    - ``i == j``: ``Wbar`` is diagonal; accumulate it (``wb``) and form ``Xim' diag(wb) Xim``, for ``r <= c``,
      the rest by symmetry;
    - otherwise, if ``n > m_i m_j``, accumulate ``Wbar`` densely and form ``C = Wbar Xjm`` or
      ``D = Wbar' Xim`` first, whichever ``rfac`` says is cheaper; if not, accumulate ``Wbar`` sparsely
      (``indReduce``, or the C's direct loop for at most 15 columns, which gives the same product) and form
      ``C`` or ``D`` by the C's ``alpha`` cost rule.

    ``leads`` holds each tensor term's ``dX`` columns and ``cache`` each index-column pair's sparsity
    (:class:`_PairIndex`), filled on first use: neither depends on ``w``. With the compiled loops
    (:data:`_KERNEL`), :func:`xwxd` calls :func:`_xwx_ij_kernel` instead, which takes the same branches.
    """
    n = k.shape[0]
    im, jm = ts[i] + dt[i] - 1, ts[j] + dt[j] - 1
    Xi, Xj = Xs[im], Xs[jm]
    mim, mjm = Xi.shape[0], Xj.shape[0]
    pim, pjm = Xi.shape[1], Xj.shape[1]
    ci, cj = int(ks[im, 0]), int(ks[jm, 0])
    Ki, Kj = k[:, ci], k[:, cj]
    if dt[i] == 1 and dt[j] == 1 and Xs[ts[i]].shape[0] == n and Xs[ts[j]].shape[0] == n:
        return (Xi[Ki] * w[:, None]).T @ Xj[Kj]
    for t in (i, j):
        if t not in leads:
            leads[t] = _lead_columns(Xs, k, ks, ts[t], dt[t]) if dt[t] > 1 else [np.ones(n, dtype=np.float64)]
    dXi, dXj = leads[i], leads[j]
    rt, ct = len(dXi), len(dXj)
    out = np.zeros((rt * pim, ct * pjm), dtype=np.float64)
    if i == j:
        for r in range(rt):
            for c in range(r, rt):
                wr = w if dt[i] == 1 else w * dXi[r] * dXi[c]
                wb = np.bincount(Ki, weights=wr, minlength=mim)
                blk = Xi.T @ (wb[:, None] * Xi)
                out[r * pim : (r + 1) * pim, c * pim : (c + 1) * pim] = blk
                out[c * pim : (c + 1) * pim, r * pim : (r + 1) * pim] = blk.T
        return out
    tensi, tensj = dt[i] > 1, dt[j] > 1
    acc_w = n > mim * mjm
    if acc_w:
        rfac = not (pim * mim * mjm + pim * pjm * mjm > mim * mjm * pjm + pim * pjm * mim)
    else:
        alpha = (2 if tensi else 1) + (1 if tensj else 0) + 1
        rfac = not (alpha * n * pim + mjm * pim * pjm < alpha * n * pjm + mim * pim * pjm)
        if mim == n:
            rfac = False
        elif mjm == n:
            rfac = True
        key = (ci, cj) if rfac else (cj, ci)
        if key not in cache:
            cache[key] = _pair_index(Ki, Kj, mjm) if rfac else _pair_index(Kj, Ki, mim)
        pair = cache[key]
    for r in range(rt):
        for c in range(ct):
            wr = w
            if tensi:
                wr = wr * dXi[r]
            if tensj:
                wr = wr * dXj[c]
            if acc_w:
                Wbar = np.bincount(Ki + mim * Kj, weights=wr, minlength=mim * mjm).reshape(mjm, mim).T
                if rfac:
                    blk = Xi.T @ (Wbar @ Xj)  # C = Wbar Xj, then Xi'C
                else:
                    blk = (Wbar.T @ Xi).T @ Xj  # D = Wbar'Xi, then D'Xj
            elif rfac:
                blk = Xi.T @ _sparse_product(pair, wr, Xj, mim)
            else:
                blk = _sparse_product(pair, wr, Xi, mjm).T @ Xj
            out[r * pim : (r + 1) * pim, c * pjm : (c + 1) * pjm] = blk
    return out


_CACHE_DESIGN = "design"
_CACHE_KERNEL = "kernel"


def _kernel_state(
    fn: str,
    cache: dict | None,
    Xs: list[np.ndarray],
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
) -> dict:
    """What the compiled loops reuse between calls, kept in ``cache`` under ``"kernel"``: each index column
    of ``k`` made contiguous, and each term's lead columns as one matrix. Both depend on the marginals,
    ``ks``, ``ts`` and ``dt`` as well as ``k``, so the cache also records a digest of those (``"design"``) and
    a call with another design is refused. Without ``cache``, a fresh dict for this call."""
    if cache is None:
        return {}
    h = hashlib.blake2b(digest_size=16)
    for M in Xs:
        h.update(repr(M.shape).encode())
        h.update(np.ascontiguousarray(M).tobytes())
    h.update(np.ascontiguousarray(ks).tobytes())
    h.update(repr((list(map(int, ts)), list(map(int, dt)))).encode())
    stamp = h.hexdigest()
    if cache.setdefault(_CACHE_DESIGN, stamp) != stamp:
        raise HgamValidationError(
            f"{fn}(): cache was filled on another design (marginals, ks, ts or dt); pass a fresh dict for "
            "each design."
        )
    return cache.setdefault(_CACHE_KERNEL, {})


_LOCKS = threading.Lock()


def _key_lock(state: dict, key: tuple[int, int]) -> threading.Lock:
    """The lock of one index-column pair of ``state``, so its sparsity is found once whichever thread asks."""
    with _LOCKS:
        return state.setdefault(("lock", key), threading.Lock())


def _pair_cost(Xs: list[np.ndarray], n: int, ts: Sequence[int], dt: Sequence[int], r: int, c: int) -> float:
    """mgcv counterpart: ``Cost`` in ``XWXd0`` (discrete.c), mgcv 1.9-4: the rough cost of one sub-block of a
    term pair, here times the pair's number of sub-blocks, since hgam forms them in one pass. It only orders
    the work."""
    Xr, Xc = Xs[ts[r] + dt[r] - 1], Xs[ts[c] + dt[c] - 1]
    cells, p = Xr.shape[0] * Xc.shape[0], min(Xr.shape[1], Xc.shape[1])
    rt = int(np.prod([Xs[ts[r] + q].shape[1] for q in range(dt[r] - 1)]))
    ct = int(np.prod([Xs[ts[c] + q].shape[1] for q in range(dt[c] - 1)]))
    blocks = rt * (rt + 1) // 2 if r == c else rt * ct
    return float(blocks) * p * (cells if cells < n else n)


def _k_column(state: dict, k: np.ndarray, c: int) -> np.ndarray:
    """Index column ``c`` of ``k``, contiguous, made once per ``state``."""
    if ("k", c) not in state:
        state[("k", c)] = np.ascontiguousarray(k[:, c])
    return state[("k", c)]


def _lead_matrix(
    state: dict,
    Xs: list[np.ndarray],
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    t: int,
) -> np.ndarray:
    """Term ``t``'s ``dX`` columns (:func:`_lead_columns`) as one C-ordered ``n x rt`` matrix, for the
    compiled loops, made once per ``state``; one shared column of ones for every single-matrix term."""
    key = ("lead", t)
    if key not in state:
        if dt[t] > 1:
            state[key] = np.ascontiguousarray(np.column_stack(_lead_columns(Xs, k, ks, ts[t], dt[t])))
        else:
            if "ones" not in state:
                state["ones"] = np.ones((k.shape[0], 1), dtype=np.float64)
            state[key] = state["ones"]
    return state[key]


def _xwx_ij_kernel(
    kern,
    Xs: list[np.ndarray],
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    w: np.ndarray,
    i: int,
    j: int,
    state: dict,
    cache: dict[tuple[int, int], _PairIndex],
) -> np.ndarray:
    """mgcv counterpart: ``XWXijs`` (discrete.c), mgcv 1.9-4, as :func:`_xwx_ij` (same branches, ``rfac`` and
    ``alpha`` rules and BLAS products), with each ``Wbar`` accumulated for every sub-block of the pair in one
    compiled pass over the rows (``kern``, :mod:`hgam.engine._xwxd_numba`); the C makes one pass per sub-block
    (``XWXd0`` calls ``XWXijs`` per ``r, c``), so this departs from its loop structure, not its sums.
    ``state`` holds the contiguous index columns and lead matrices (:func:`_kernel_state`)."""
    n = k.shape[0]
    im, jm = ts[i] + dt[i] - 1, ts[j] + dt[j] - 1
    Xi, Xj = Xs[im], Xs[jm]
    mim, mjm = Xi.shape[0], Xj.shape[0]
    pim, pjm = Xi.shape[1], Xj.shape[1]
    ci, cj = int(ks[im, 0]), int(ks[jm, 0])
    if dt[i] == 1 and dt[j] == 1 and Xs[ts[i]].shape[0] == n and Xs[ts[j]].shape[0] == n:
        return (Xi[k[:, ci]] * w[:, None]).T @ Xj[k[:, cj]]
    Ki, Kj = _k_column(state, k, ci), _k_column(state, k, cj)
    Li, Lj = _lead_matrix(state, Xs, k, ks, ts, dt, i), _lead_matrix(state, Xs, k, ks, ts, dt, j)
    rt, ct = Li.shape[1], Lj.shape[1]
    out = np.zeros((rt * pim, ct * pjm), dtype=np.float64)
    if i == j:
        wb = kern.acc_diag(Ki, w, Li, mim)
        for r in range(rt):
            for c in range(r, rt):
                blk = Xi.T @ (wb[:, r, c][:, None] * Xi)
                out[r * pim : (r + 1) * pim, c * pim : (c + 1) * pim] = blk
                out[c * pim : (c + 1) * pim, r * pim : (r + 1) * pim] = blk.T
        return out
    acc_w = n > mim * mjm
    if acc_w:
        rfac = not (pim * mim * mjm + pim * pjm * mjm > mim * mjm * pjm + pim * pjm * mim)
        W4 = kern.acc_dense(Ki, Kj, w, Li, Lj, mim, mjm)
    else:
        alpha = (2 if dt[i] > 1 else 1) + (1 if dt[j] > 1 else 0) + 1
        rfac = not (alpha * n * pim + mjm * pim * pjm < alpha * n * pjm + mim * pim * pjm)
        if mim == n:
            rfac = False
        elif mjm == n:
            rfac = True
        key = (ci, cj) if rfac else (cj, ci)
        with _key_lock(state, key):  # term pairs on other threads may need the same one
            if key not in cache:
                cache[key] = _pair_index(Ki, Kj, mjm) if rfac else _pair_index(Kj, Ki, mim)
        pair = cache[key]
        V = kern.acc_sparse(pair.inverse, w, Li, Lj, pair.cols.size)
    for r in range(rt):
        for c in range(ct):
            if acc_w:
                Wbar = W4[:, :, r, c]
                blk = Xi.T @ (Wbar @ Xj) if rfac else (Wbar.T @ Xi).T @ Xj
            else:
                vals = np.ascontiguousarray(V[:, r, c])
                if rfac:
                    blk = Xi.T @ kern.sparse_mult(pair.entry_rows, pair.cols, vals, Xj, mim)
                else:
                    blk = kern.sparse_mult(pair.entry_rows, pair.cols, vals, Xi, mjm).T @ Xj
            out[r * pim : (r + 1) * pim, c * pjm : (c + 1) * pjm] = blk
    return out


def xwxd(
    X: Sequence[np.ndarray],
    w: np.ndarray,
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    v: Sequence[np.ndarray],
    qc: Sequence[int],
    drop: Sequence[int] | None = None,
    lt: Sequence[int] | None = None,
    rt: Sequence[int] | None = None,
    cache: dict | None = None,
) -> np.ndarray:
    """mgcv counterpart: ``XWXd`` (misc.r) over ``XWXd0`` and ``XWXd1`` (discrete.c), mgcv 1.9-4.

    ``X'WX`` for the compact design (arguments as :func:`xbd`), ``W = diag(w)``. Each term pair's block is
    formed unconstrained (``XWXijs``, :func:`_xwx_ij`), then each constrained tensor term's rows are mapped by
    ``Z'`` and its columns by ``Z`` (:func:`ztb`), as ``XWXd0`` does after its block loop.

    ``lt`` (0-based term indices) selects the terms, in the order given, for a symmetric block (``XWXd1``);
    ``rt``, if given, must equal it. With neither, every term in order, and ``drop`` (0-based coefficient
    positions) removes those rows and columns, as bam's call does.

    Refused: ``rt`` different from ``lt`` (mgcv 1.9-1's ``XWXd1`` returns blocks that disagree with its own
    full ``XWXd`` there, and the 1.9-4 code is the same; DEFERRED); ``drop`` together with ``lt`` (misc.r
    re-bases it through ``lpip`` and then drops columns only); sparse marginals (``sXWXd``); a marginal with
    more than one index column; AR weights (``ar.stop``, not an argument here).

    ``cache`` (optional, hgam's): a dict kept between calls on the same ``k``, to hold each index-column
    pair's sparsity, which does not change with ``w``. Not an mgcv argument; the result does not depend on it.
    The cache records the ``k`` it was filled on (shape and a BLAKE2b digest of its values); a call with
    another ``k`` is refused, since the cached structure would give a wrong ``X'WX``. With the compiled loops
    it also keeps their contiguous index columns and lead matrices, and records the rest of the design
    (:func:`_kernel_state`).
    """
    fn = "xwxd"
    pairs = {} if cache is None else cache
    leads: dict[int, list[np.ndarray]] = {}
    Xs, k, ks, vs, pt, width = _check_compact(fn, X, k, ks, ts, dt, v, qc)
    if cache is not None:
        _check_cache(fn, cache, k)
    state = _kernel_state(fn, cache, Xs, ks, ts, dt) if _KERNEL is not None else {}
    nt = len(ts)
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    if w.shape[0] != k.shape[0]:
        raise HgamValidationError(f"{fn}(): w has {w.shape[0]} entries for {k.shape[0]} data rows.")
    if (lt is not None or rt is not None) and drop is not None and len(drop) > 0:
        raise HgamNotImplementedError(
            f"{fn}(): drop together with lt is not ported (misc.r's XWXd drops only columns there)."
        )
    if lt is None and rt is None:
        terms = list(range(nt))
    else:
        terms = _terms(fn, "lt", lt if lt is not None else rt, nt)  # type: ignore[arg-type]
        if lt is not None and rt is not None and _terms(fn, "rt", rt, nt) != terms:
            raise HgamNotImplementedError(
                f"{fn}(): rt different from lt (a rectangular block, XWXd1 with nrs != ncs) is not ported: "
                "mgcv's own result there disagrees with its full XWXd."
            )

    def constrained(r: int, c: int) -> np.ndarray:
        if _KERNEL is not None:
            blk = _xwx_ij_kernel(_KERNEL, Xs, k, ks, ts, dt, w, r, c, state, pairs)
        else:
            blk = _xwx_ij(Xs, k, ks, ts, dt, w, r, c, leads, pairs)
        if dt[r] > 1 and qc[r] != 0:
            blk = ztb(blk, vs[r], int(qc[r]), pt[r])
        if dt[c] > 1 and qc[c] != 0:
            blk = ztb(blk.T, vs[c], int(qc[c]), pt[c]).T
        return blk

    start = np.concatenate(([0], np.cumsum([width[t] for t in terms])))
    out = np.zeros((int(start[-1]), int(start[-1])), dtype=np.float64)

    def place(ab: tuple[int, int]) -> None:
        a, b = ab
        r, c = terms[a], terms[b]
        blk = constrained(r, c) if r <= c else constrained(c, r).T
        out[start[a] : start[a + 1], start[b] : start[b + 1]] = blk
        out[start[b] : start[b + 1], start[a] : start[a + 1]] = blk.T

    blocks = [(a, b) for a in range(len(terms)) for b in range(a, len(terms))]
    if _KERNEL is not None and pool_size() > 1:
        # XWXd0's parallel loop: the blocks go to the threads costliest first (its revsort), and each is
        # written to its own place, so the result does not depend on the threads. What the blocks share is
        # filled first.
        for t in terms:
            last = ts[t] + dt[t] - 1
            _k_column(state, k, int(ks[last, 0]))
            _lead_matrix(state, Xs, k, ks, ts, dt, t)
        n = k.shape[0]
        blocks.sort(key=lambda ab: -_pair_cost(Xs, n, ts, dt, terms[ab[0]], terms[ab[1]]))
        for _ in ordered_map(place, blocks, ahead=len(blocks)):
            pass
    else:
        for ab in blocks:
            place(ab)
    if drop is not None and len(drop) > 0:
        keep = np.ones(out.shape[0], dtype=bool)
        keep[np.asarray(drop, dtype=np.intp)] = False
        out = out[np.ix_(keep, keep)]
    return out


def xwyd(
    X: Sequence[np.ndarray],
    w: np.ndarray,
    y: np.ndarray,
    k: np.ndarray,
    ks: np.ndarray,
    ts: Sequence[int],
    dt: Sequence[int],
    v: Sequence[np.ndarray],
    qc: Sequence[int],
    drop: Sequence[int] | None = None,
    lt: Sequence[int] | None = None,
    lpip: Sequence[Sequence[int]] | None = None,
    cache: dict | None = None,
) -> np.ndarray:
    """mgcv counterpart: ``XWyd`` (misc.r) and ``XWyd`` (discrete.c) over ``singleXty`` and ``tensorXty``,
    mgcv 1.9-4.

    ``X'Wy`` for the compact design (arguments as :func:`xbd`), ``y`` a vector or a matrix with one column per
    product. A single-matrix term is ``X' t`` with ``t`` the sum of ``w y`` over the rows taking each unique
    row (``singleXty``); a tensor term repeats that on the final marginal for each column ``r`` of the other
    marginals' row tensor product, ``w y dX[:, r]`` (``tensorXty``), then applies ``Z'`` (:func:`ztb`). With
    the compiled loops (:data:`_KERNEL`) every ``r`` is summed in one pass.

    ``lt`` (0-based term indices) selects the terms whose rows are returned, in that order. ``drop``
    (0-based coefficient positions of the full design) is removed; with ``lt`` it is re-based to the selected
    terms through ``lpip`` (``which(lpi %in% drop)``), which is then required.

    Refused as in :func:`xwxd`: sparse marginals (``sXyd``), more than one index column, AR weights.

    ``cache`` (optional, hgam's) is :func:`xwxd`'s: with the compiled loops it keeps their contiguous index
    columns and lead matrices between calls, and may be the dict ``xwxd`` is given. The result does not
    depend on it.
    """
    fn = "xwyd"
    Xs, k, ks, vs, pt, width = _check_compact(fn, X, k, ks, ts, dt, v, qc)
    state: dict = {}
    if _KERNEL is not None:
        if cache is not None:
            _check_cache(fn, cache, k)
        state = _kernel_state(fn, cache, Xs, ks, ts, dt)
    nt = len(ts)
    n = k.shape[0]
    w = np.asarray(w, dtype=np.float64).reshape(-1)
    Y = np.asarray(y, dtype=np.float64)
    matrix = Y.ndim == 2
    if not matrix:
        Y = Y.reshape(-1, 1)
    if w.shape[0] != n or Y.shape[0] != n:
        raise HgamValidationError(f"{fn}(): w and y must have one row per data row ({n}).")
    terms = list(range(nt)) if lt is None else _terms(fn, "lt", lt, nt)
    drop_idx = None
    if drop is not None and len(drop) > 0:
        drop_idx = np.asarray(drop, dtype=np.intp)
        if lt is not None:
            if lpip is None:
                raise HgamValidationError(
                    f"{fn}(): drop with lt needs lpip to re-base drop to the selected terms."
                )
            lpi = np.concatenate([np.asarray(lpip[i], dtype=np.intp) for i in terms])
            drop_idx = np.flatnonzero(np.isin(lpi, drop_idx))
    WY = Y * w[:, None]
    parts = []
    for i in terms:
        last = ts[i] + dt[i] - 1
        Xm = Xs[last]
        Kd = k[:, ks[last, 0]]
        m = Xm.shape[0]
        if _KERNEL is not None:
            L, Kc = _lead_matrix(state, Xs, k, ks, ts, dt, i), _k_column(state, k, int(ks[last, 0]))
            xy0 = np.empty((L.shape[1] * Xm.shape[1], Y.shape[1]), dtype=np.float64)
            for c in range(Y.shape[1]):
                t = _KERNEL.acc_xty(Kc, np.ascontiguousarray(WY[:, c]), L, m)
                xy0[:, c] = (Xm.T @ t).T.reshape(-1)  # sub-block r is Xm' t[:, r]
        else:
            lead = _lead_columns(Xs, k, ks, ts[i], dt[i]) if dt[i] > 1 else [np.ones(n, dtype=np.float64)]
            xy0 = np.empty((len(lead) * Xm.shape[1], Y.shape[1]), dtype=np.float64)
            for c in range(Y.shape[1]):
                for r, dx in enumerate(lead):
                    t = np.bincount(Kd, weights=WY[:, c] * dx if dt[i] > 1 else WY[:, c], minlength=m)
                    xy0[r * Xm.shape[1] : (r + 1) * Xm.shape[1], c] = Xm.T @ t
        if dt[i] > 1 and qc[i] != 0:
            xy0 = ztb(xy0, vs[i], int(qc[i]), pt[i])
        parts.append(xy0)
    out = np.concatenate(parts, axis=0)
    if drop_idx is not None:
        out = np.delete(out, drop_idx, axis=0)
    return out if matrix else out[:, 0]
