"""``bam(discrete=TRUE)``'s compact design: the marginal matrices ``Xd`` and their index ``kd``.

mgcv counterpart: the ``if (discretize)`` block of ``bam`` (bam.r, mgcv 1.9-4, "kb indexes blocks, k indexes
marginal matrices"), over ``discrete.mf``'s ``k``, ``ks`` and ``nr`` and ``terms2tensor`` (bam.r) for the
parametric part. ``gam.setup`` builds every basis on ``discrete.mf``'s padded frame ``mf0``
(:func:`~hgam.frontend.discrete.discrete_index`); each marginal matrix is that basis at the first
``nr[variable]`` rows of ``mf0``, the variable's unique (binned, shuffled) values, and ``kd[i, ks[j]]`` is
the row of marginal ``j`` that data row ``i`` takes. :func:`~hgam.engine.discrete_ops.xbd` multiplies by the
result without forming the n-row model matrix.

Blocks are laid out in hgam's coefficient order (the intercept, then ``model.terms``), which is mgcv's for a
formula whose parametric terms come first. Indices are 0-based as in :mod:`hgam.engine.discrete_ops`.

Ported terms, the ones the exit formula reaches: the intercept, factor main effects and two-factor
interactions beside both main effects (``terms2tensor``'s contrasted margins, in reverse variable order);
numeric main effects (``terms2tensor``'s ``model.matrix(~ x)[, -1]``: one margin, the column's compressed
values); ``cr`` alone (one constrained marginal), with a numeric ``by`` (the ``by`` column, then the
unconstrained basis) or with a factor ``by``, one block per level (the level's dummy ``by.var == by.level``,
then the constrained basis, ``dt = 2``); two-margin ``ti`` of cr margins (each margin constrained,
``qc = 0``); ``sz`` (a factor indicator margin and the unconstrained cr margin, under ``smoothCon``'s
Kronecker sum-to-zero contrast, ``qc = -1``); ``re`` of one factor (``smooth.construct.re.smooth.spec``'s
``model.matrix(~ g - 1)``, one marginal: a one-variable ``re`` has ``dim`` 1, so bam's ``tensor.possible``
marking leaves it a plain smooth and its marginal is ``G$X[1:nr, first.para:last.para]``, the level indicator,
``qc = 0``), alone or with a numeric ``by`` (the ``by`` column first, then the indicator, ``dt = 2``).
Everything else is refused by name. ``drop`` (``gam.side`` on te terms) is never set, since no ported term
reaches it; the fit sets it to the columns hgam's rank pivot removes.

:meth:`CompactDesign.cross_products` is hgam's substitution for ``XWXd`` / ``XWyd``, not mgcv's path:
it gathers the dense rows of one block of data rows at a time from this design and accumulates
``X_b' W_b X_b`` and ``X_b' W_b z_b`` with BLAS. That is faster in NumPy than ``XWXd``'s per-sub-block
passes at every share of unique index pairs measured, 0.95 down to 0.0002, at 10^5 to 10^7 rows (finding 0003,
"Slice 3c attempt" and "Slice 3c, step 2"; Jonathan's decision on PR #89), so the fit always takes it.

Blocks listed in :attr:`CompactDesign.indexed` (every ``re``, with or without a numeric ``by``) are the
exception: their products are accumulated by their index column, as ``XWXd`` does, and only the other blocks'
dense rows are gathered (:meth:`CompactDesign._indexed_cross_products`). At p = 1111, about 1100 of them
``re``, one fit took 13.5 to 15.4 s at 10^5 rows instead of 70.4 s (finding 0006, "Slice 2, second step");
with the production formula's by block indexed too, 620.6 s at 9 x 10^6 instead of 1022.3 s (finding 0006,
"Slice 9, sixth step").

These block loops and :meth:`CompactDesign.diag_xvx`'s run on the pool of threads a fit or a prediction opens
(``nthreads``, :mod:`hgam.engine.parallel`). Each block is formed on one thread and the blocks are added in
their order, so the numbers are those of one thread.

The distinct-row reduction (:class:`DistinctRows`) is hgam's own step, not mgcv's (Jonathan's option (c)
on PR #93): ``X'WX``, ``X'Wz``, ``X beta`` and ``diag(X V X')`` depend on a data row only through its row
of the index columns the design refers to, so :meth:`CompactDesign.cross_products` sums ``w`` and ``w z``
over the data rows sharing one (``bincount``) and forms the products on the distinct rows, and
:meth:`CompactDesign.xb` and :meth:`CompactDesign.diag_xvx` form ``X beta`` and ``diag(X V X')`` there and
gather them back. :meth:`CompactDesign.diag_xvx` over every term is chunked dense rows too, not
``diagXVXd``. Exact up to summation order (finding 0003, "Slice 3c, step 2").
"""

import contextlib
import contextvars
import threading
from collections.abc import Callable, Iterator, Mapping
from dataclasses import dataclass
from functools import cached_property

import numpy as np
from scipy import sparse

import hgam.engine.discrete_ops as discrete_ops
from hgam.engine.discrete_ops import diagxvxd, xbd, xwxd, xwyd, ztb
from hgam.engine.gam_basis_cr import constraint_frame, cr_basis, ti_margins
from hgam.engine.gam_basis_parametric import parametric_design
from hgam.engine.gam_basis_re import re_basis
from hgam.engine.gam_predict import TermState, _codes
from hgam.engine.gam_term_build import (
    build_python_cr_by_factor_term,
    build_python_cr_term,
    build_python_sz_term,
    ti_constraint_rows,
    ti_term_knots,
)
from hgam.engine.gam_term_spec import ModelSpec, TermSpec
from hgam.engine.parallel import ordered_map
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.discrete import (
    DiscreteIndex,
    _factor_names,
    _new_groups,
    compress_covariates,
    discrete_index,
    parametric_terms,
    stack_index,
)

__all__ = [
    "CHUNK_BYTES",
    "DISTINCT_SHARE",
    "CompactDesign",
    "DistinctRows",
    "compact_design",
    "distinct_rows",
    "predict_compact_design",
    "predict_compact_ported",
    "predict_index",
]

CHUNK_BYTES = 4 * 2**20
"""The memory one block of dense design rows takes in :meth:`CompactDesign.cross_products`: 4 MB, about
4 000 rows at p = 132, so a block's gather and its BLAS product stay in cache. Measured on the large frame at
n = 10^5, p = 132, single-threaded BLAS (0.2 slice 3c, step 1a): one X'WX and X'Wz took 0.120 s with blocks of
4 096 rows, 0.19 s with 65 536 or 250 000, against 0.121 s for the dense design's products."""


@dataclass(frozen=True)
class DistinctRows:
    """The distinct rows of the index columns a compact design refers to: ``first`` holds the first data row
    taking each (in data order), and ``inverse`` the distinct row each data row takes,
    so ``k[first][inverse]`` equals ``k`` on those columns. hgam's, no mgcv counterpart."""

    first: np.ndarray
    inverse: np.ndarray

    @property
    def size(self) -> int:
        return int(self.first.size)

    def sum(self, values: np.ndarray) -> np.ndarray:
        """``values`` summed over the data rows taking each distinct row."""
        return np.bincount(self.inverse, weights=values, minlength=self.size)


DISTINCT_SHARE = 0.9
"""``compact_design`` uses the distinct-row reduction only when at most this share of the data rows is
distinct. Measured, one X'WX + X'Wz, tier 1, one thread (finding 0003, "Slice 3c, step 2"): at 0.99 and
0.999 distinct (the synthetic large frame) it gained nothing (1.44 s both at 10^6; 0.162 against 0.136 s at
10^5); at 0.64 it took 0.095 against 0.164 s, and at 0.13 0.234 against 1.47 s. Above the share the fit runs
on every data row exactly as before the reduction, so its rounding is unchanged where nothing is gained."""


def distinct_rows(k: np.ndarray, ks: np.ndarray) -> DistinctRows:
    """The :class:`DistinctRows` of ``k``'s columns that ``ks`` refers to. Each row's columns are packed into
    one int64 key when their ranges allow (one sort of n keys); otherwise the rows are compared column by
    column (``np.unique(axis=0)``)."""
    k = np.asarray(k)
    cols = sorted({c for a, b in np.asarray(ks) for c in range(int(a), int(b))})
    if k.shape[0] == 0:
        return DistinctRows(np.zeros(0, dtype=np.intp), np.zeros(0, dtype=np.intp))
    sizes = [int(k[:, c].max()) + 1 for c in cols]
    if float(np.prod(np.asarray(sizes, dtype=np.float64))) < 2.0**62:
        # The key ((0 * m1 + c1) * m2 + c2) * ..., built in place from k's columns: no copy of k[:, cols]
        # (the fit's memory at 10^7, finding 0003). Integer arithmetic, so the keys are exact.
        key = np.zeros(k.shape[0], dtype=np.int64)
        for c, m in zip(cols, sizes, strict=True):
            key *= m
            key += k[:, c]
        _, first, inverse = np.unique(key, return_index=True, return_inverse=True)
        del key
    else:
        _, first, inverse = np.unique(k[:, cols], axis=0, return_index=True, return_inverse=True)
    # Data order, not key order: where every row is distinct the products sum in the data rows' own order.
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    inverse = rank[inverse.reshape(-1)]
    return DistinctRows(first[order].astype(np.intp, copy=False), inverse.astype(np.intp, copy=False))


@dataclass(frozen=True)
class CompactDesign:
    """mgcv's ``G$Xd``, ``G$kd``, ``G$ks``, ``G$ts``, ``G$dt``, ``G$v``, ``G$qc`` and ``attr(G$Xd, "lpip")``,
    0-based, with each block's label (``names(G$ts)``). ``compact_design`` never sets ``drop``; the fit sets
    it to the columns hgam's rank pivot removes (0-based positions in the full layout). ``rows``, when set,
    is the distinct-row reduction :meth:`cross_products` and :meth:`xb` work on (hgam's); ``None`` works on
    every data row. ``indexed`` lists the blocks (positions in ``ts``) whose products
    :meth:`cross_products` accumulates by their index column rather than through the dense rows: one
    marginal, no constraint, or a one-column ``by`` marginal before it (``compact_design`` puts every ``re``
    block there, with or without a numeric ``by``)."""

    X: tuple[np.ndarray, ...]
    k: np.ndarray
    ks: np.ndarray
    ts: tuple[int, ...]
    dt: tuple[int, ...]
    v: tuple[np.ndarray, ...]
    qc: tuple[int, ...]
    lpip: tuple[np.ndarray, ...]
    labels: tuple[str, ...]
    drop: np.ndarray | None = None
    rows: DistinctRows | None = None
    indexed: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        for i in self.indexed:
            if (
                not 0 <= i < len(self.ts)
                or self.dt[i] not in (1, 2)
                or self.qc[i] != 0
                or (self.dt[i] == 2 and self.X[self.ts[i]].shape[1] != 1)
            ):
                raise HgamValidationError(
                    f"CompactDesign: indexed block {i} must be one marginal with no constraint (dt 1, qc 0), "
                    f"or a one-column by marginal and one marginal (dt 2, qc 0); there are {len(self.ts)} "
                    "blocks."
                )
        if self.rows is not None and self.rows.inverse.shape[0] != self.k.shape[0]:
            raise HgamValidationError(
                f"CompactDesign: rows maps {self.rows.inverse.shape[0]} data rows but k has "
                f"{self.k.shape[0]}; recompute it with distinct_rows(k, ks) or set rows=None."
            )

    @property
    def n_coef(self) -> int:
        return int(sum(ix.size for ix in self.lpip))

    def xb(self, beta: np.ndarray, lt: list[int] | None = None) -> np.ndarray:
        """``X beta`` (:func:`~hgam.engine.discrete_ops.xbd`) on this design; with ``rows``, formed on the
        distinct rows and gathered back to the data rows."""
        eta = xbd(
            self.X,
            beta,
            self._k_rows,
            self.ks,
            self.ts,
            self.dt,
            self.v,
            self.qc,
            drop=self.drop,
            lt=lt,
            lpip=self.lpip,
        )
        return eta if self.rows is None else eta[self.rows.inverse]

    def diag_xvx(
        self,
        V: np.ndarray,
        lt: list[int] | None = None,
        rt: list[int] | None = None,
        block_rows: int | None = None,
    ) -> np.ndarray:
        """``diag(X V X')`` on this design, one entry per data row, with ``drop`` and ``lpip``; ``V`` is the
        covariance of the coefficients left after ``drop``. With ``rows``, formed on the distinct rows and
        gathered back to the data rows (hgam's step: each entry depends on a data row only through its row of
        the index columns).

        With ``lt`` or ``rt`` given this is :func:`~hgam.engine.discrete_ops.diagxvxd` (``diagXVXd``, misc.r).
        Over every term (both ``None``, what ``predict.bamd`` asks for at ``type = "link"``) it is hgam's
        substitution, as :meth:`cross_products` is for ``XWXd``: the dense rows of one block at a time
        (:meth:`_blocks_t`) and ``rowSums((X_b V) * X_b)`` by BLAS. Measured at 10^6 rows, one thread, on
        the exit formula's Vp: 1.29 s against ``diagxvxd``'s 69.4 s on the synthetic frame, 0.16 s against
        5.37 s on the whole-year frame, agreeing to 1.6e-11 relative (finding 0003, "Slice 4"). ``diagxvxd``
        makes one ``Xbd`` pass over every row per column of ``V`` in NumPy, where mgcv's ``diagXVXt`` is
        compiled C.
        """
        if lt is not None or rt is not None:
            d = diagxvxd(
                self.X,
                V,
                self._k_rows,
                self.ks,
                self.ts,
                self.dt,
                self.v,
                self.qc,
                drop=self.drop,
                lt=lt,
                rt=rt,
                lpip=self.lpip,
            )
            return d if self.rows is None else d[self.rows.inverse]
        V = np.asarray(V, dtype=np.float64)
        if V.shape != (self.width, self.width):
            raise HgamValidationError(
                f"diag_xvx: V must be {self.width} x {self.width} (the kept columns); got {V.shape}."
            )
        k_all = None if self.rows is None else self._k_rows
        n = self.k.shape[0] if self.rows is None else self.rows.size
        d = np.empty(n, dtype=np.float64)

        def block(start: int, stop: int, xt: np.ndarray) -> None:
            d[start:stop] = np.einsum("ij,ij->j", V @ xt, xt)

        for _ in self._map_blocks(block, block_rows, k_all):
            pass
        return d if self.rows is None else d[self.rows.inverse]

    @cached_property
    def _k_rows(self) -> np.ndarray:
        """``k`` at the rows the products run over: the distinct rows with ``rows``, else every data row.

        With ``rows`` it is a read-only copy that owns its data, so the ``xwxd`` / ``xwyd`` cache stamps it
        once rather than hashing it on every call."""
        if self.rows is None:
            return self.k
        k_rows = self.k[self.rows.first]  # indexing by an array copies
        k_rows.flags.writeable = False
        return k_rows

    @cached_property
    def _pair_cache(self) -> dict:
        """``cache`` for :func:`~hgam.engine.discrete_ops.xwxd` and ``xwyd`` on :attr:`_k_rows`, kept between
        calls."""
        return {}

    @property
    def width(self) -> int:
        """The number of columns left after ``drop``."""
        return self.n_coef - (0 if self.drop is None else len(self.drop))

    def _rows_t(
        self,
        start: int,
        stop: int,
        XT: list[np.ndarray],
        out: np.ndarray,
        k_all: np.ndarray | None = None,
        terms: tuple[int, ...] | None = None,
        lpip: tuple[np.ndarray, ...] | None = None,
    ) -> np.ndarray:
        """Rows ``start`` to ``stop - 1`` of the dense model matrix, transposed (``n_coef`` by the rows) into
        ``out`` (C-contiguous), every column kept. ``XT`` holds each marginal transposed, so each gather is
        ``np.take`` along the rows of a small matrix, and a tensor term's last Kronecker factor is written
        straight into its rows of ``out`` when the term has no constraint. ``k_all`` is the index the rows are
        taken from (default ``k``). ``terms`` (default every block) are the blocks written, each to its rows
        ``lpip[i]`` of ``out`` (default :attr:`lpip`)."""
        k = (self.k if k_all is None else k_all)[start:stop]
        nb = k.shape[0]
        lpip = self.lpip if lpip is None else lpip
        for i in range(len(self.ts)) if terms is None else terms:
            first = self.ts[i]
            ix = np.asarray(lpip[i], dtype=np.intp)
            span: slice | np.ndarray = ix
            if ix.size and ix[-1] - ix[0] + 1 == ix.size and np.all(np.diff(ix) == 1):
                span = slice(int(ix[0]), int(ix[-1]) + 1)
            block = np.take(XT[first], k[:, self.ks[first, 0]], axis=1)
            for m in range(first + 1, first + self.dt[i]):
                nxt = np.take(XT[m], k[:, self.ks[m, 0]], axis=1)
                shape = (block.shape[0], nxt.shape[0], nb)
                if m == first + self.dt[i] - 1 and self.qc[i] == 0 and isinstance(span, slice):
                    np.multiply(block[:, None, :], nxt[None, :, :], out=out[span].reshape(shape))
                    block = None
                    break
                block = (block[:, None, :] * nxt[None, :, :]).reshape(-1, nb)
            if block is None:
                continue
            if self.qc[i] != 0:
                block = ztb(block, self.v[i], self.qc[i], block.shape[0])
            out[span] = block
        return out

    def _transposed_marginals(self) -> list[np.ndarray]:
        return [np.ascontiguousarray(M.T) for M in self.X]

    def _keep(self) -> np.ndarray | None:
        if self.drop is None or len(self.drop) == 0:
            return None
        return np.setdiff1d(np.arange(self.n_coef), np.asarray(self.drop, dtype=np.intp))

    def dense_rows(self, start: int, stop: int) -> np.ndarray:
        """Rows ``start`` to ``stop - 1`` of the dense model matrix, in coefficient order, without the
        ``drop`` columns. Each term's rows are its marginals' indexed rows, multiplied as a row-wise
        Kronecker product (first marginal slowest, as ``tensorXj``) and mapped through the constraint
        (``X Z = (Z' X')'`` by :func:`~hgam.engine.discrete_ops.ztb`). hgam's helper for
        :meth:`cross_products`; no mgcv counterpart.
        """
        nb = self.k[start:stop].shape[0]
        xt = self._rows_t(start, stop, self._transposed_marginals(), np.empty((self.n_coef, nb)))
        keep = self._keep()
        return (xt if keep is None else xt[keep]).T

    def row_sums(self, values: np.ndarray) -> np.ndarray:
        """``values`` (one entry per data row) summed onto the rows :meth:`cross_products` runs over: the
        distinct rows with ``rows``, else ``values`` as it is."""
        return values if self.rows is None else self.rows.sum(values)

    def cross_products(
        self, w: np.ndarray, wz: np.ndarray, block_rows: int | None = None, *, summed: bool = False
    ) -> tuple[np.ndarray, np.ndarray]:
        """``X'WX`` and ``X'(w z)`` on this design, accumulated over blocks of data rows.

        hgam's substitution for ``XWXd`` / ``XWyd`` (misc.r), not mgcv's path (module docstring): each block's
        dense rows come from the compact design as in :meth:`dense_rows`, so no ``n x p`` matrix is formed.
        With ``rows``, ``w`` and ``wz`` are first summed over the data rows sharing a distinct row and the
        blocks run over the distinct rows. The result is the dense ``X'WX`` up to summation order.
        ``block_rows`` defaults to the most rows that fit in :data:`CHUNK_BYTES`. ``summed`` says ``w`` and
        ``wz`` are already :meth:`row_sums`, so a caller need not hold the longer vectors meanwhile.

        With Numba installed (the extra ``fast``), ``block_rows`` not given and the distinct-row reduction on
        (``rows`` set), mgcv's own path is taken instead: :func:`~hgam.engine.discrete_ops.xwxd` and
        :func:`~hgam.engine.discrete_ops.xwyd` with ``drop``, on the same rows, through the compiled loops
        (Jonathan's decision on PR #93; the ``rows`` condition is his Q1 answer on PR #96: without the
        reduction the kernel was no faster and kept 232 MB more at 10^6). Each index-column pair's sparsity
        and the loops' lead matrices are kept between calls (:attr:`_pair_cache`).
        """
        w = np.asarray(w, dtype=np.float64)
        wz = np.asarray(wz, dtype=np.float64)
        n, p = self.k.shape[0], self.width
        if summed and self.rows is not None:
            n = self.rows.size
        if w.shape != (n,) or wz.shape != (n,):
            raise HgamValidationError(
                f"cross_products: w and wz must each have {n} entries; got {w.shape} and {wz.shape}."
            )
        k_all = None
        if self.rows is not None:
            k_all = self._k_rows
            if not summed:
                w, wz = self.row_sums(w), self.row_sums(wz)
        if discrete_ops._KERNEL is not None and block_rows is None and self.rows is not None:
            a = (self.ks, self.ts, self.dt, self.v, self.qc)
            xx = xwxd(self.X, w, self._k_rows, *a, drop=self.drop, cache=self._pair_cache)
            xy = xwyd(self.X, np.ones_like(wz), wz, self._k_rows, *a, drop=self.drop, cache=self._pair_cache)
            return xx, xy
        if self.indexed:
            return self._indexed_cross_products(w, wz, block_rows, k_all)
        xx = np.zeros((p, p), dtype=np.float64)
        xy = np.zeros(p, dtype=np.float64)

        def block(start: int, stop: int, xt: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
            return (xt * w[start:stop]) @ xt.T, xt @ wz[start:stop]

        # Added in the blocks' order whatever the number of threads, so the sums are the same.
        for xx_b, xy_b in self._map_blocks(block, block_rows, k_all):
            xx += xx_b
            xy += xy_b
        return xx, xy

    def _indexed_cross_products(
        self, w: np.ndarray, wz: np.ndarray, block_rows: int | None, k_all: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """:meth:`cross_products` with the :attr:`indexed` blocks accumulated by their index column.

        mgcv counterpart: ``XWXijs`` (discrete.c, mgcv 1.9-4) for a pair of single-marginal blocks without
        constraint, the branches it takes for ``re``: for a block with itself, ``i == j && si == 1``, "just
        accumulate diagonal" (``M' diag(wb) M``, ``wb`` the weights summed over the marginal's rows,
        ``bincount``); for two indexed blocks, ``M_a' C M_b`` with ``C`` the weights summed over the pairs of
        rows (SciPy COO, as ``XWXd``'s sparse ``indReduce``). ``XWyd``'s single-marginal path for ``X'Wz``:
        ``M' bincount(k, w z)``. hgam's own step for an indexed block against the other blocks: their dense
        rows (as :meth:`cross_products`) multiplied by ``w`` and summed into the marginal's rows,
        ``S = sum_i w_i e_{k_i} x_i'``, block by block, then ``M' S``; ``XWXd`` forms the same product through
        each other marginal's index instead. Each product is the dense one up to summation order.

        A block with a numeric ``by`` (``dt`` 2: the one-column ``by`` marginal, then the indicator) has the
        row ``s_i e_{k_i}``, ``s_i`` the row's ``by`` value; hgam's step folds ``s`` into the weights above
        (``w s^2`` on the diagonal, ``w s_a s_b`` over pairs, ``w s z`` for ``X'Wz``, ``s_i`` in ``S``'s
        scatter), so its columns leave the dense rows (finding 0006, "Slice 9, sixth step": at 9 x 10^6 rows
        the production formula's ``s(company, bs="re", by=prefWO)`` held 100 of the 182 gathered columns).

        Per call this costs O(n p_d^2) for the ``p_d`` columns of the other blocks, where the dense rows cost
        O(n p^2) for all ``p``: the ``re`` blocks of the production formula hold about 1200 of its 1282
        columns (finding 0006).
        """
        index = self.k if k_all is None else k_all
        n = index.shape[0]
        indexed = self.indexed
        others = tuple(i for i in range(len(self.ts)) if i not in indexed)
        cols_d = (
            np.concatenate([np.asarray(self.lpip[i], dtype=np.intp) for i in others])
            if others
            else np.zeros(0, dtype=np.intp)
        )
        p_d = cols_d.size
        # Each other block's rows in the stacked dense rows (0..p_d-1), in the order of ``others``.
        local: list[np.ndarray] = [np.zeros(0, dtype=np.intp)] * len(self.ts)
        at = 0
        for i in others:
            size = np.asarray(self.lpip[i]).size
            local[i] = np.arange(at, at + size, dtype=np.intp)
            at += size
        local_t = tuple(local)
        last = {j: self.ts[j] + self.dt[j] - 1 for j in indexed}
        marg = {j: self.X[last[j]] for j in indexed}
        kcol = {j: index[:, self.ks[last[j], 0]] for j in indexed}
        nr = {j: marg[j].shape[0] for j in indexed}
        # The by value of each row (None without a by): s_i = X[ts][k[i, ks[ts]], 0].
        by = {
            j: (
                np.take(self.X[self.ts[j]][:, 0], index[:, self.ks[self.ts[j], 0]])
                if self.dt[j] == 2
                else None
            )
            for j in indexed
        }

        xx_dd = np.zeros((p_d, p_d), dtype=np.float64)
        xy_d = np.zeros(p_d, dtype=np.float64)
        s_j = {j: np.zeros((nr[j], p_d), dtype=np.float64) for j in indexed}
        if p_d:
            rows = block_rows if block_rows is not None else max(1, CHUNK_BYTES // (8 * p_d))
            rows = min(rows, max(n, 1))
            XT = self._transposed_marginals()
            local_buffers = threading.local()
            ones = np.ones(rows, dtype=np.float64)
            indptr = np.arange(rows + 1, dtype=index.dtype)

            def chunk(start: int) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
                stop = min(n, start + rows)
                nb = stop - start
                full = nb == rows
                if not hasattr(local_buffers, "x"):
                    local_buffers.x = np.empty((p_d, rows), dtype=np.float64)
                    local_buffers.w = np.empty((rows, p_d), dtype=np.float64)
                out = local_buffers.x if full else np.empty((p_d, nb), dtype=np.float64)
                xt = self._rows_t(start, stop, XT, out, k_all, terms=others, lpip=local_t)
                # The weighted rows, rows by columns (C order), so the sparse product below reads them in
                # place; written once, they serve X'WX as well.
                wx = local_buffers.w if full else np.empty((nb, p_d), dtype=np.float64)
                np.multiply(xt.T, w[start:stop, None], out=wx)
                scattered = []
                for j in indexed:
                    # Row r of the chunk adds its weighted row (times its by value, if any) to row
                    # kcol[j][r] of S_j: one entry per column, so the CSC arrays are the index itself.
                    data = ones[:nb] if by[j] is None else by[j][start:stop]
                    scatter = sparse.csc_matrix(
                        (data, kcol[j][start:stop], indptr[: nb + 1]), shape=(nr[j], nb)
                    )
                    scattered.append(scatter @ wx)
                return wx.T @ xt.T, xt @ wz[start:stop], scattered

            # Added in the chunks' order whatever the number of threads, so the sums are the same.
            for xx_b, xy_b, scattered in ordered_map(chunk, range(0, n, rows)):
                xx_dd += xx_b
                xy_d += xy_b
                for j, s_b in zip(indexed, scattered, strict=True):
                    s_j[j] += s_b

        p_all = self.n_coef
        xx = np.zeros((p_all, p_all), dtype=np.float64)
        xy = np.zeros(p_all, dtype=np.float64)
        xx[np.ix_(cols_d, cols_d)] = xx_dd
        xy[cols_d] = xy_d
        for a, j in enumerate(indexed):
            cj = np.asarray(self.lpip[j], dtype=np.intp)
            mj = marg[j]
            sj = by[j]
            wj = w if sj is None else w * sj
            wb = np.bincount(kcol[j], weights=wj if sj is None else wj * sj, minlength=nr[j])
            xx[np.ix_(cj, cj)] = mj.T @ (wb[:, None] * mj)
            xy[cj] = mj.T @ np.bincount(kcol[j], weights=wz if sj is None else wz * sj, minlength=nr[j])
            if p_d:
                block = mj.T @ s_j[j]
                xx[np.ix_(cj, cols_d)] = block
                xx[np.ix_(cols_d, cj)] = block.T
            for o in indexed[a + 1 :]:
                co = np.asarray(self.lpip[o], dtype=np.intp)
                wo = wj if by[o] is None else wj * by[o]
                pairs = sparse.coo_matrix((wo, (kcol[j], kcol[o])), shape=(nr[j], nr[o])).tocsr()
                block = mj.T @ (pairs @ marg[o])
                xx[np.ix_(cj, co)] = block
                xx[np.ix_(co, cj)] = block.T
        keep = self._keep()
        if keep is None:
            return xx, xy
        return xx[np.ix_(keep, keep)], xy[keep]

    def r_factor(self, basis: np.ndarray, block_rows: int | None = None) -> np.ndarray:
        """The triangle ``R`` of ``X N = Q R`` for a ``(width, q)`` basis ``N``, without the ``n x p`` matrix.

        TSQR over the blocks of :meth:`cross_products`: ``R`` is carried from block to block as the QR of
        ``[R; X_b N]``, which is a QR of ``X N`` up to the signs of ``R``'s rows, so its singular values are
        those of ``X N``. hgam's helper for the rank pivot
        (:func:`~hgam.engine.gam_rank_pivot.pivot_kept`); no mgcv counterpart (bam's own pivot is in
        ``Sl.fitChol``, on ``X'WX``).
        """
        basis = np.asarray(basis, dtype=np.float64)
        if basis.ndim != 2 or basis.shape[0] != self.width:
            raise HgamValidationError(
                f"r_factor: the basis must have {self.width} rows (the kept columns); "
                f"got shape {basis.shape}."
            )
        q = basis.shape[1]
        r = np.zeros((0, q), dtype=np.float64)
        for _, _, xt in self._blocks_t(block_rows):
            r = np.linalg.qr(np.vstack([r, xt.T @ basis]), mode="r")
        return r if r.shape[0] else np.zeros((min(1, q), q), dtype=np.float64)

    def _map_blocks[R](
        self,
        work: Callable[[int, int, np.ndarray], R],
        block_rows: int | None = None,
        k_all: np.ndarray | None = None,
    ) -> Iterator[R]:
        """``work(start, stop, X_b')`` for each block of :meth:`_blocks_t`, in order, on the open pool of
        threads if there is one (:mod:`hgam.engine.parallel`). Each thread has its own buffer, so ``work``
        must not return ``X_b'`` or a view of it."""
        n = (self.k if k_all is None else k_all).shape[0]
        rows = block_rows if block_rows is not None else max(1, CHUNK_BYTES // (8 * self.n_coef))
        rows = min(rows, max(n, 1))
        XT = self._transposed_marginals()
        keep = self._keep()
        buffers = threading.local()

        def one(start: int) -> R:
            stop = min(n, start + rows)
            if stop - start < rows:
                out = np.empty((self.n_coef, stop - start), dtype=np.float64)
            else:
                if not hasattr(buffers, "x"):
                    buffers.x = np.empty((self.n_coef, rows), dtype=np.float64)
                out = buffers.x
            xt = self._rows_t(start, stop, XT, out, k_all)
            return work(start, stop, xt if keep is None else xt[keep])

        return ordered_map(one, range(0, n, rows))

    def _blocks_t(
        self, block_rows: int | None, k_all: np.ndarray | None = None
    ) -> Iterator[tuple[int, int, np.ndarray]]:
        """``(start, stop, X_b')`` for each block of data rows, the kept columns only, transposed. The array
        is reused between blocks, so a caller uses each before asking for the next. ``block_rows`` defaults
        to the most rows that fit in :data:`CHUNK_BYTES`. ``k_all`` is the index the rows are taken from
        (default ``k``, every data row)."""
        n = (self.k if k_all is None else k_all).shape[0]
        rows = block_rows if block_rows is not None else max(1, CHUNK_BYTES // (8 * self.n_coef))
        rows = min(rows, max(n, 1))
        XT = self._transposed_marginals()
        keep = self._keep()
        buffer = np.empty((self.n_coef, rows), dtype=np.float64)
        for start in range(0, n, rows):
            stop = min(n, start + rows)
            out = buffer if stop - start == rows else np.empty((self.n_coef, stop - start), dtype=np.float64)
            xt = self._rows_t(start, stop, XT, out, k_all)
            yield start, stop, (xt if keep is None else xt[keep])


class _Builder:
    """The block loop's running state: ``k`` (marginal counter) is ``len(X)``, ``kb`` is ``len(ts)``."""

    def __init__(self, index: DiscreteIndex) -> None:
        self.index = index
        self.X: list[np.ndarray] = []
        self.ks: list[tuple[int, int]] = []
        self.ts: list[int] = []
        self.dt: list[int] = []
        self.v: list[np.ndarray] = []
        self.qc: list[int] = []
        self.lpip: list[np.ndarray] = []
        self.labels: list[str] = []
        self.indexed: list[int] = []
        self.n_coef = 0

    def rows(self, name: str, values: np.ndarray) -> np.ndarray:
        """``values`` (a basis on ``mf0``'s rows) at ``name``'s first ``nr`` rows: ``X[1:dk$nr[termk], ]``."""
        values = np.asarray(values, dtype=np.float64)
        return values[: self.index.nr[name]].reshape(self.index.nr[name], -1)

    def block(
        self, label: str, margins: list[tuple[str, np.ndarray]], width: int, v: list[float], qc: int
    ) -> None:
        self.ts.append(len(self.X))
        self.dt.append(len(margins))
        for name, matrix in margins:
            column = self.index.column_of[name]
            self.X.append(self.rows(name, matrix))
            self.ks.append((column, column + 1))
        self.v.append(np.asarray(v, dtype=np.float64))
        self.qc.append(qc)
        self.lpip.append(np.arange(self.n_coef, self.n_coef + width, dtype=np.intp))
        self.labels.append(label)
        self.n_coef += width


def _parametric(builder: _Builder, term: TermSpec, model: ModelSpec, frame: Mapping[str, np.ndarray]) -> None:
    """``terms2tensor`` (bam.r) for one factor term: ``model.matrix(~ x)[, -1]`` per variable, an
    interaction's margins taken from its last variable to its first (``for (j in ord[i]:1)``), so the first
    varies fastest."""
    assert term.levels is not None  # TermSpec guarantees this for basis='parametric'
    if len(term.variables) > 2:
        raise HgamNotImplementedError(
            f"compact_design: {term.label!r} is an interaction of more than two factors; terms2tensor's "
            "margins for it are not ported."
        )
    mains = {t.variables[0] for t in model.terms if t.basis == "parametric" and len(t.variables) == 1}
    if len(term.variables) == 2 and not set(term.variables) <= mains:
        raise HgamNotImplementedError(
            f"compact_design: {term.label!r} is an interaction without both main effects; terms2tensor "
            "gives a margin with no contrast there (factors attribute 2), which is not ported."
        )
    margins = [
        (name, parametric_design((np.asarray(frame[name], dtype=np.int64),), (levels,)))
        for name, levels in reversed(list(zip(term.variables, term.levels, strict=True)))
    ]
    width = int(np.prod([levels - 1 for levels in term.levels]))
    builder.block(term.label, margins, width, [], 0)


def _numeric(builder: _Builder, term: TermSpec, frame: Mapping[str, np.ndarray]) -> None:
    """``terms2tensor`` (bam.r) for a numeric main effect: ``model.matrix(~ x)[, -1]`` on ``mf0``, the
    column's compressed values as one one-column margin, ``dt`` 1, ``qc`` 0."""
    name = term.variables[0]
    builder.block(term.label, [(name, np.asarray(frame[name], dtype=np.float64))], 1, [], 0)


def _level_indicator(codes: np.ndarray, level: int) -> np.ndarray:
    """``as.numeric(by.var == by.level)`` (bam.r, the discrete design's factor-by dummy) on 0-based codes."""
    return (np.asarray(codes, dtype=np.int64) == level).astype(np.float64)


def _smooth(builder: _Builder, term: TermSpec, frame: Mapping[str, np.ndarray]) -> None:
    """One smooth's block: a ``by`` column first, then the margins (``inherits(.., "tensor.smooth")``) or the
    smooth's own constrained columns ``G$X[, first.para:last.para]``."""
    if (term.by_factor is not None and term.basis != "cr") or (
        term.by is not None and term.basis not in ("cr", "re")
    ):
        raise HgamNotImplementedError(
            f"compact_design: {term.label!r} has a by variable on a {term.basis!r} term; only a factor by "
            "on cr, and a numeric by on cr or re, are ported."
        )
    if term.basis == "re":
        # bam.r's "not a tensor smooth" branch: G$X[1:nr, first.para:last.para], the indicator of each of the
        # factor's first nr rows of mf0 (its levels, in discrete.mf's order), no constraint.
        assert term.n_levels is not None  # TermSpec guarantees this for basis='re'
        group = np.asarray(frame[term.variables[0]], dtype=np.int64)
        design = re_basis(group, term.n_levels)[0]
        if term.by is None:
            builder.indexed.append(len(builder.ts))
            builder.block(term.label, [(term.variables[0], design)], term.n_levels, [], 0)
            return
        # A numeric by (apply.by = FALSE): the by values are the block's first marginal, the unscaled
        # indicator its second (dt 2); cross_products folds the by into the indexed accumulation's weights.
        margins = [(term.by, np.asarray(frame[term.by], dtype=np.float64)), (term.variables[0], design)]
        builder.indexed.append(len(builder.ts))
        builder.block(term.label, margins, term.n_levels, [], 0)
        return
    if term.basis == "cr":
        x = np.asarray(frame[term.variables[0]], dtype=np.float64)
        if term.by_factor is not None:
            # A factor by level (bam.r: "create dummy by variable", by.var == by.level on the by factor's nr
            # rows of mf0) is the block's first marginal; the second is G$X's columns for the smooth, which
            # with apply.by = FALSE is the constrained basis on mf0, unmasked (smoothCon's factor-by branch
            # keeps the constraint taken over the whole column). Every group code equals by_level, so
            # build_python_cr_by_factor_term's mask zeroes nothing.
            assert term.by_level is not None  # TermSpec guarantees this alongside by_factor
            extract = build_python_cr_by_factor_term(x, np.full(x.shape[0], term.by_level, np.int64), term)
            margins = [
                (term.by_factor, _level_indicator(frame[term.by_factor], term.by_level)),
                (term.variables[0], extract.design),
            ]
            builder.block(term.label, margins, extract.design.shape[1], [], 0)
            return
        if term.by is None:
            extract = build_python_cr_term(x, term)
            builder.block(term.label, [(term.variables[0], extract.design)], extract.design.shape[1], [], 0)
            return
        # apply.by = FALSE: the by values are their own marginal and the basis is unconstrained, unscaled.
        extract = build_python_cr_term(x, term, by=np.asarray(frame[term.by], dtype=np.float64))
        assert extract.knots is not None
        design = cr_basis(x, np.asarray(extract.knots, dtype=np.float64), term.shrink)[0]
        margins = [(term.by, np.asarray(frame[term.by], dtype=np.float64)), (term.variables[0], design)]
        builder.block(term.label, margins, design.shape[1], [], 0)
        return
    if term.basis == "ti":
        if len(term.variables) != 2:
            raise HgamNotImplementedError(f"compact_design: {term.label!r} has other than two margins.")
        x1, x2 = (np.asarray(frame[name], dtype=np.float64) for name in term.variables)
        (d1, _), (d2, _) = ti_margins(
            x1, x2, *ti_term_knots(x1, x2, term), **ti_constraint_rows(x1, x2, term)
        )
        margins = [(term.variables[0], d1), (term.variables[1], d2)]
        builder.block(term.label, margins, d1.shape[1] * d2.shape[1], [], 0)
        return
    if term.basis == "sz":
        assert term.n_levels is not None  # assemble_model_design refuses an sz term without it
        factor, smoothed = term.variables
        group = np.asarray(frame[factor], dtype=np.int64)
        x = np.asarray(frame[smoothed], dtype=np.float64)
        extract = build_python_sz_term(x, group, term.n_levels, term)
        assert extract.knots is not None
        base = cr_basis(x, np.asarray(extract.knots, dtype=np.float64))[0]
        p0 = base.shape[1]
        margins = [(factor, np.eye(term.n_levels, dtype=np.float64)[group]), (smoothed, base)]
        # qrc = c(unused, n_levels, p0): one sum-to-zero contrast of dimension n_levels, p0 constraints.
        builder.block(
            term.label, margins, extract.design.shape[1], [1.0, float(term.n_levels), float(p0)], -1
        )
        return
    raise HgamNotImplementedError(
        f"compact_design: {term.label!r} is basis={term.basis!r}; only cr, ti, sz, re and factor terms "
        "are ported."
    )


def compact_design(
    model: ModelSpec,
    data: Mapping[str, np.ndarray],
    response: np.ndarray,
    index: DiscreteIndex | None = None,
) -> CompactDesign:
    """mgcv counterpart: the ``if (discretize)`` block of ``bam`` (bam.r), mgcv 1.9-4, over ``discrete.mf``.

    ``data`` and ``response`` are what :func:`~hgam.frontend.bam_fit.fit_engine_bam` receives (factors as
    0-based level codes). The bases are built on ``mf0`` with every constraint taken over its rows, as
    ``gam.setup`` builds them there.

    ``select`` changes the penalties only, so it does not reach this design. A fit that hgam's rank pivot
    reduces (``pivot_design``) carries fewer coefficients than ``n_coef``; the caller sets ``drop``.
    ``index``, when given, is :func:`~hgam.frontend.discrete.discrete_index` of the same arguments, so a
    caller that already has it does not compute it twice. ``rows`` is set to the distinct-row reduction
    (:func:`distinct_rows`, hgam's), once per design, when at most :data:`DISTINCT_SHARE` of rows are
    distinct.

    Raises:
        HgamNotImplementedError: a term this module does not port (module docstring).
    """
    if index is None:
        index = discrete_index(model, data, response)
    frame = index.mf0
    builder = _Builder(index)
    with constraint_frame(frame):
        builder.block("(Intercept)", [("(Intercept)", np.ones((1, 1), dtype=np.float64))], 1, [], 0)
        for term in model.terms:
            if term.basis == "parametric":
                _parametric(builder, term, model, frame)
            elif term.basis == "numeric":
                _numeric(builder, term, frame)
            else:
                _smooth(builder, term, frame)
    return CompactDesign(
        X=tuple(builder.X),
        k=index.k,
        ks=np.asarray(builder.ks, dtype=np.intp),
        ts=tuple(builder.ts),
        dt=tuple(builder.dt),
        v=tuple(builder.v),
        qc=tuple(builder.qc),
        lpip=tuple(builder.lpip),
        labels=tuple(builder.labels),
        indexed=tuple(builder.indexed),
        rows=_reduction(index.k, np.asarray(builder.ks, dtype=np.intp)),
    )


_KERNEL_ALL_ROWS: contextvars.ContextVar[bool] = contextvars.ContextVar("hgam_kernel_all_rows", default=False)
"""Set by :func:`kernel_on_every_row` for the length of one ``bam(..., kernel_all_rows=True)`` fit."""


def kernel_all_rows() -> bool:
    """Whether the fit running in this context takes the compiled kernel on every row."""
    return _KERNEL_ALL_ROWS.get()


@contextlib.contextmanager
def kernel_on_every_row(on: bool) -> Iterator[None]:
    """While the block runs, :func:`compact_design` sets ``rows`` whatever the share of distinct rows, so
    :meth:`CompactDesign.cross_products` takes the compiled ``XWXd`` / ``XWyd`` kernel on every row.
    ``bam(..., kernel_all_rows=True)`` uses it; it needs the extra ``fast`` (Numba). hgam's option; no
    mgcv counterpart (mgcv's ``XWXd`` is always its C kernel)."""
    if on and discrete_ops._KERNEL is None:
        raise HgamNotImplementedError(
            "bam(): kernel_all_rows=True needs the optional extra hgam[fast] (Numba), which is not "
            "installed; install it with `pip install 'hgam[fast]'`, or leave kernel_all_rows=False."
        )
    token = _KERNEL_ALL_ROWS.set(on)
    try:
        yield
    finally:
        _KERNEL_ALL_ROWS.reset(token)


def _reduction(k: np.ndarray, ks: np.ndarray) -> DistinctRows | None:
    """:func:`distinct_rows`, when at most :data:`DISTINCT_SHARE` of the data rows are distinct, or always
    under :func:`kernel_on_every_row`."""
    rows = distinct_rows(k, ks)
    if kernel_all_rows():
        return rows
    return rows if rows.size <= DISTINCT_SHARE * k.shape[0] else None


def predict_compact_ported(model: ModelSpec) -> bool:
    """Whether :func:`predict_compact_design` builds every term of ``model``: the terms :func:`compact_design`
    ports (module docstring). A model with any other term keeps the dense prediction route."""
    mains = {t.variables[0] for t in model.terms if t.basis == "parametric" and len(t.variables) == 1}
    for term in model.terms:
        if term.basis == "parametric":
            if len(term.variables) > 2 or (len(term.variables) == 2 and not set(term.variables) <= mains):
                return False
        elif term.basis == "numeric":
            continue
        elif (term.by_factor is not None and term.basis != "cr") or (
            term.by is not None and term.basis not in ("cr", "re")
        ):
            return False
        elif term.basis == "ti":
            if len(term.variables) != 2:
                return False
        elif term.basis not in ("cr", "sz", "re"):
            return False
    return True


def predict_index(model: ModelSpec, data: Mapping[str, np.ndarray]) -> DiscreteIndex:
    """mgcv counterpart: ``discrete.mf`` (bam.r) with ``full = TRUE`` as ``predict.bamd`` calls it on
    ``newdata``, mgcv 1.9-4, after ``predict.bamd`` removes the padding (``dk$mf[[i]][1:dk$nr[i]]``).

    Each smooth's covariate groups (``check.term``'s, :func:`~hgam.frontend.discrete._new_groups`) are
    compressed by ``compress.df`` at ``m = NULL``, then each factor of a parametric term not yet done, then
    the intercept column. Departure from mgcv: the unique rows are not shuffled (``compress.df``'s
    ``sample`` under ``temp.seed(8547)``) and no padding is drawn, so ``mf0`` holds each variable's
    ``nr`` unique values only. Both change the order of a marginal's rows and ``k`` together, never
    ``X[k, ]``, so eta and se are unchanged; and they never draw from R's stream for rows that are then
    dropped. The values each data row takes are :func:`~hgam.frontend.discrete.discretise_frame`'s.
    """
    factors = _factor_names(model)
    groups = _new_groups(model)
    done = {v for g in groups for v in g}
    for term in parametric_terms(model):
        for name in term.variables:
            if name not in done:
                groups.append((name,))
                done.add(name)
    mf0: dict[str, np.ndarray] = {}
    columns: list[np.ndarray] = []
    column_of: dict[str, int] = {}
    nr: dict[str, int] = {}
    n = None
    for group in groups:
        values = {}
        for name in group:
            if name not in data:
                raise HgamValidationError(f"predict: newdata does not carry column {name!r}.")
            values[name] = np.asarray(data[name], dtype=np.float64)
        compressed = compress_covariates(values, frozenset(v for v in group if v in factors))
        for name in group:
            mf0[name] = compressed.values[name]
            column_of[name] = len(columns)
            nr[name] = compressed.nr
        columns.append(compressed.index)
        n = compressed.index.shape[0]
    if n is None:
        raise HgamNotImplementedError("predict_index: a model with no covariates is not ported here.")
    columns.append(np.zeros(n, dtype=np.int64))
    column_of["(Intercept)"] = len(columns) - 1
    nr["(Intercept)"] = 1
    mf0["(Intercept)"] = np.ones(1, dtype=np.float64)
    return DiscreteIndex(mf0=mf0, k=stack_index(columns), column_of=column_of, nr=nr)


def _predict_smooth(builder: _Builder, state: TermState, frame: Mapping[str, np.ndarray]) -> None:
    """One smooth's block at ``newdata``'s unique values: ``predict.bamd``'s smooth loop (bam.r), a ``by``
    column first, then ``PredictMat`` of each margin (or of the smooth) from the fit's stored knots and
    constraints (:class:`~hgam.engine.gam_predict.TermState`), as :func:`_smooth` lays the blocks out."""
    term = state.term
    if term.basis == "cr":
        x = np.asarray(frame[term.variables[0]], dtype=np.float64)
        design = cr_basis(x, state.knots[0])[0]
        if term.by_factor is not None:
            # predict.bamd's dummy by variable on newdata's levels, then PredictMat with the fit's constraint
            assert term.n_levels is not None and term.by_level is not None
            codes = _codes(frame, term.by_factor, term.n_levels, term)
            design = design @ state.constraint[0]
            margins = [
                (term.by_factor, _level_indicator(codes, term.by_level)),
                (term.variables[0], design),
            ]
            builder.block(term.label, margins, design.shape[1], [], 0)
            return
        if term.by is None:
            design = design @ state.constraint[0]
            builder.block(term.label, [(term.variables[0], design)], design.shape[1], [], 0)
            return
        margins = [(term.by, np.asarray(frame[term.by], dtype=np.float64)), (term.variables[0], design)]
        builder.block(term.label, margins, design.shape[1], [], 0)
        return
    if term.basis == "ti":
        x1, x2 = (np.asarray(frame[name], dtype=np.float64) for name in term.variables)
        d1 = cr_basis(x1, state.knots[0])[0] @ state.constraint[0]
        d2 = cr_basis(x2, state.knots[1])[0] @ state.constraint[1]
        margins = [(term.variables[0], d1), (term.variables[1], d2)]
        builder.block(term.label, margins, d1.shape[1] * d2.shape[1], [], 0)
        return
    if term.basis == "re":
        # PredictMat for re: model.matrix(~ g - 1) at newdata's levels, the fit's level set; indexed as in
        # compact_design.
        assert term.n_levels is not None
        group = _codes(frame, term.variables[0], term.n_levels, term)
        design = np.eye(term.n_levels, dtype=np.float64)[group]
        if term.by is None:
            builder.indexed.append(len(builder.ts))
            builder.block(term.label, [(term.variables[0], design)], term.n_levels, [], 0)
            return
        # a numeric by: the by column, then the unscaled indicator (apply.by = FALSE); indexed as in
        # compact_design
        margins = [(term.by, np.asarray(frame[term.by], dtype=np.float64)), (term.variables[0], design)]
        builder.indexed.append(len(builder.ts))
        builder.block(term.label, margins, term.n_levels, [], 0)
        return
    if term.basis == "sz":
        assert term.n_levels is not None
        factor, smoothed = term.variables
        group = _codes(frame, factor, term.n_levels, term)
        base = cr_basis(np.asarray(frame[smoothed], dtype=np.float64), state.knots[0])[0]
        p0 = base.shape[1]
        margins = [(factor, np.eye(term.n_levels, dtype=np.float64)[group]), (smoothed, base)]
        builder.block(
            term.label, margins, p0 * (term.n_levels - 1), [1.0, float(term.n_levels), float(p0)], -1
        )
        return
    raise HgamNotImplementedError(
        f"predict_compact_design: {term.label!r} is basis={term.basis!r}; only cr, ti, sz, re and factor "
        "terms are ported."
    )


def predict_compact_design(
    model: ModelSpec,
    states: tuple[TermState, ...],
    data: Mapping[str, np.ndarray],
    drop: np.ndarray | None = None,
) -> CompactDesign:
    """mgcv counterpart: ``predict.bamd`` (bam.r), mgcv 1.9-4, from ``discrete.mf`` on ``newdata`` to
    ``attr(Xd, "lpip")``: the compact design of ``newdata`` that ``Xbd`` and ``diagXVXd`` predict from.

    ``data`` is the new data, encoded (factor codes, floats), before any binning: the index is
    :func:`predict_index`. Marginals are built at each variable's unique values from the fit's term states
    (``PredictMat`` with the fit's knots and constraints), parametric margins by ``terms2tensor`` as in
    :func:`compact_design`. ``drop`` is the fit's ``dinfo$drop`` (hgam: the columns its rank pivot removed).
    ``rows`` is set as :func:`compact_design` sets it.

    Raises:
        HgamNotImplementedError: a term outside :func:`predict_compact_ported`; a factor level the fit did
            not see.
    """
    if len(states) != len(model.terms):
        raise HgamValidationError(
            f"predict_compact_design: {len(states)} term state(s) for {len(model.terms)} term(s)."
        )
    if not predict_compact_ported(model):
        raise HgamNotImplementedError(
            "predict_compact_design: the model has a term compact_design does not port (only cr, ti, sz, re "
            "and factor terms); predict it through the dense design."
        )
    index = predict_index(model, data)
    frame = index.mf0
    builder = _Builder(index)
    builder.block("(Intercept)", [("(Intercept)", np.ones((1, 1), dtype=np.float64))], 1, [], 0)
    for state in states:
        term = state.term
        if term.basis == "parametric":
            assert term.levels is not None
            for name, levels in zip(term.variables, term.levels, strict=True):
                _codes(frame, name, levels, term)
            _parametric(builder, term, model, frame)
        elif term.basis == "numeric":
            _numeric(builder, term, frame)
        else:
            _predict_smooth(builder, state, frame)
    ks = np.asarray(builder.ks, dtype=np.intp)
    return CompactDesign(
        X=tuple(builder.X),
        k=index.k,
        ks=ks,
        ts=tuple(builder.ts),
        dt=tuple(builder.dt),
        v=tuple(builder.v),
        qc=tuple(builder.qc),
        lpip=tuple(builder.lpip),
        labels=tuple(builder.labels),
        indexed=tuple(builder.indexed),
        drop=drop,
        rows=_reduction(index.k, ks),
    )
