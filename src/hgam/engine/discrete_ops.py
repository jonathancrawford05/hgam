"""Products with the compact design of a discrete ``bam`` fit, without forming the n-row model matrix.

``bam(discrete = TRUE)`` stores its design as a list of marginal model matrices ``Xd``, each with one row per
unique (binned) covariate value, and an integer index matrix ``kd`` with one row per data row: row ``i`` of a
single-matrix term is ``Xd[[ts]][kd[i, ks[ts, 1]], ]``, and a tensor term's row is the row-wise Kronecker
product of its ``dt`` marginals' indexed rows, mapped through the term's identifiability constraint. ``by``
variables enter as a one-column marginal in front of the term's own.

mgcv counterpart: ``Xbd`` (misc.r) over ``Xbd``, ``singleXb``, ``tensorXb``, ``tensorXj`` and ``Zb``
(discrete.c), mgcv 1.9-4. The C loops are NumPy array operations in the same order: ``dgemv`` / ``dgemm`` are
``@`` and the per-row gathers are fancy indexing.

Indices here are 0-based: ``k``, ``ts`` and ``lt`` are mgcv's minus one, ``ks`` is mgcv's ``ks - 1`` (so each
row is a half-open column range of ``k``), and ``drop`` and ``lpip`` hold 0-based coefficient positions.
"""

from collections.abc import Sequence

import numpy as np

from hgam.errors import HgamNotImplementedError, HgamValidationError

__all__ = ["tensor_xb", "single_xb", "xbd", "zb"]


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
    """
    p = [M.shape[1] for M in Xs]
    pb = int(np.prod(p[:-1]))
    pd = p[-1]
    b = zb(beta, v, qc, pb * pd) if qc != 0 else beta
    C = Xs[-1] @ b.reshape(pb, pd).T  # md by pb
    kd = k[:, kstart[-1]]
    n = k.shape[0]
    f = np.zeros(n, dtype=np.float64)
    for i in range(pb):
        work = np.ones(n, dtype=np.float64)
        q, jp = pb, i
        for ell in range(len(Xs) - 1):
            q //= p[ell]
            col, jp = divmod(jp, q)
            work *= Xs[ell][k[:, kstart[ell]], col]
        f += C[kd, i] * work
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
    k = np.asarray(k, dtype=np.intp)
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
