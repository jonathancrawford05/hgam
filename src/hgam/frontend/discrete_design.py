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
``cr`` alone (one constrained marginal) or with a numeric ``by`` (the ``by`` column, then the unconstrained
basis); two-margin ``ti`` of cr margins (each margin constrained, ``qc = 0``); ``sz`` (a factor indicator
margin and the unconstrained cr margin, under ``smoothCon``'s Kronecker sum-to-zero contrast, ``qc = -1``).
Everything else is refused by name. ``drop`` (``gam.side`` on te terms) is never set, since no ported term
reaches it; the fit sets it to the columns hgam's rank pivot removes.

:meth:`CompactDesign.cross_products` is hgam's substitution for ``XWXd`` / ``XWyd``, not mgcv's path:
it gathers the dense rows of one block of data rows at a time from this design and accumulates
``X_b' W_b X_b`` and ``X_b' W_b z_b`` with BLAS. That is faster in NumPy than ``XWXd``'s per-sub-block
passes at every share of unique index pairs measured, 0.95 down to 0.0002, at 10^5 to 10^7 rows (finding 0003,
"Slice 3c attempt" and "Slice 3c, step 2"; Jonathan's decision on PR #89), so the fit always takes it.
"""

from collections.abc import Iterator, Mapping
from dataclasses import dataclass

import numpy as np

from hgam.engine.discrete_ops import xbd, ztb
from hgam.engine.gam_basis_cr import constraint_frame, cr_basis, ti_margins
from hgam.engine.gam_basis_parametric import parametric_design
from hgam.engine.gam_term_build import (
    build_python_cr_term,
    build_python_sz_term,
    ti_constraint_rows,
    ti_term_knots,
)
from hgam.engine.gam_term_spec import ModelSpec, TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.discrete import DiscreteIndex, discrete_index

__all__ = ["CHUNK_BYTES", "CompactDesign", "compact_design"]

CHUNK_BYTES = 4 * 2**20
"""The memory one block of dense design rows takes in :meth:`CompactDesign.cross_products`: 4 MB, about
4 000 rows at p = 132, so a block's gather and its BLAS product stay in cache. Measured on the large frame at
n = 10^5, p = 132, single-threaded BLAS (0.2 slice 3c, step 1a): one X'WX and X'Wz took 0.120 s with blocks of
4 096 rows, 0.19 s with 65 536 or 250 000, against 0.121 s for the dense design's products."""


@dataclass(frozen=True)
class CompactDesign:
    """mgcv's ``G$Xd``, ``G$kd``, ``G$ks``, ``G$ts``, ``G$dt``, ``G$v``, ``G$qc`` and ``attr(G$Xd, "lpip")``,
    0-based, with each block's label (``names(G$ts)``). ``compact_design`` never sets ``drop``; the fit sets
    it to the columns hgam's rank pivot removes (0-based positions in the full layout)."""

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

    @property
    def n_coef(self) -> int:
        return int(sum(ix.size for ix in self.lpip))

    def xb(self, beta: np.ndarray, lt: list[int] | None = None) -> np.ndarray:
        """``X beta`` (:func:`~hgam.engine.discrete_ops.xbd`) on this design."""
        return xbd(
            self.X,
            beta,
            self.k,
            self.ks,
            self.ts,
            self.dt,
            self.v,
            self.qc,
            drop=self.drop,
            lt=lt,
            lpip=self.lpip,
        )

    @property
    def width(self) -> int:
        """The number of columns left after ``drop``."""
        return self.n_coef - (0 if self.drop is None else len(self.drop))

    def _rows_t(self, start: int, stop: int, XT: list[np.ndarray], out: np.ndarray) -> np.ndarray:
        """Rows ``start`` to ``stop - 1`` of the dense model matrix, transposed (``n_coef`` by the rows) into
        ``out`` (C-contiguous), every column kept. ``XT`` holds each marginal transposed, so each gather is
        ``np.take`` along the rows of a small matrix, and a tensor term's last Kronecker factor is written
        straight into its rows of ``out`` when the term has no constraint."""
        k = self.k[start:stop]
        nb = k.shape[0]
        for i, first in enumerate(self.ts):
            ix = np.asarray(self.lpip[i], dtype=np.intp)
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

    def cross_products(
        self, w: np.ndarray, wz: np.ndarray, block_rows: int | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        """``X'WX`` and ``X'(w z)`` on this design, accumulated over blocks of data rows.

        hgam's substitution for ``XWXd`` / ``XWyd`` (misc.r), not mgcv's path (module docstring): each block's
        dense rows come from the compact design as in :meth:`dense_rows`, so no ``n x p`` matrix is formed.
        The result is the dense ``X'WX`` up to summation order. ``block_rows`` defaults to the most rows that
        fit in :data:`CHUNK_BYTES`.
        """
        w = np.asarray(w, dtype=np.float64)
        wz = np.asarray(wz, dtype=np.float64)
        n, p = self.k.shape[0], self.width
        if w.shape != (n,) or wz.shape != (n,):
            raise HgamValidationError(
                f"cross_products: w and wz must each have {n} entries; got {w.shape} and {wz.shape}."
            )
        xx = np.zeros((p, p), dtype=np.float64)
        xy = np.zeros(p, dtype=np.float64)
        for start, stop, xt in self._blocks_t(block_rows):
            xx += (xt * w[start:stop]) @ xt.T
            xy += xt @ wz[start:stop]
        return xx, xy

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

    def _blocks_t(self, block_rows: int | None) -> Iterator[tuple[int, int, np.ndarray]]:
        """``(start, stop, X_b')`` for each block of data rows, the kept columns only, transposed. The array
        is reused between blocks, so a caller uses each before asking for the next. ``block_rows`` defaults
        to the most rows that fit in :data:`CHUNK_BYTES`."""
        n = self.k.shape[0]
        rows = block_rows if block_rows is not None else max(1, CHUNK_BYTES // (8 * self.n_coef))
        rows = min(rows, max(n, 1))
        XT = self._transposed_marginals()
        keep = self._keep()
        buffer = np.empty((self.n_coef, rows), dtype=np.float64)
        for start in range(0, n, rows):
            stop = min(n, start + rows)
            out = buffer if stop - start == rows else np.empty((self.n_coef, stop - start), dtype=np.float64)
            xt = self._rows_t(start, stop, XT, out)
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


def _smooth(builder: _Builder, term: TermSpec, frame: Mapping[str, np.ndarray]) -> None:
    """One smooth's block: a ``by`` column first, then the margins (``inherits(.., "tensor.smooth")``) or the
    smooth's own constrained columns ``G$X[, first.para:last.para]``."""
    if term.by_factor is not None or (term.by is not None and term.basis != "cr"):
        raise HgamNotImplementedError(
            f"compact_design: {term.label!r} has a by variable on a {term.basis!r} term; only a numeric by "
            "on cr is ported."
        )
    if term.basis == "cr":
        x = np.asarray(frame[term.variables[0]], dtype=np.float64)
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
        f"compact_design: {term.label!r} is basis={term.basis!r}; only cr, ti, sz and factor terms are "
        "ported."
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
    caller that already has it does not compute it twice.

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
    )
