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
reaches it.
"""

import functools
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.linalg.blas import dsyrk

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
from hgam.errors import HgamNotImplementedError
from hgam.frontend.discrete import DiscreteIndex, discrete_index

__all__ = ["BLOCK_BYTES", "CompactDesign", "compact_design"]

BLOCK_BYTES = 4 * 2**20
"""The largest dense block of design rows :meth:`CompactDesign.cross_products` forms at once (4 MB: about
3 970 rows at the exit model's 132 coefficients). Far below the plan's 256 MB ceiling because it is faster:
the two block buffers are reused for every block and stay in cache between the gather and the product.
Measured at 10^5 rows of the large-frame benchmark, one thread, best of nine: 0.104 to 0.108 s per X'WX at
4 MB, against 0.110 to 0.123 s at 8 MB, 0.16 s at 16 MB, 0.23 s at 256 MB, and 0.109 to 0.119 s for the dense
product."""


@dataclass(frozen=True)
class _GatherTerm:
    """One term's entry in ``CompactDesign._gather_plan``."""

    margins_t: tuple[np.ndarray, ...]
    columns: tuple[int, ...]
    v: np.ndarray
    qc: int
    mask: np.ndarray
    target: np.ndarray
    run: slice | None


@dataclass(frozen=True)
class CompactDesign:
    """mgcv's ``G$Xd``, ``G$kd``, ``G$ks``, ``G$ts``, ``G$dt``, ``G$v``, ``G$qc`` and ``attr(G$Xd, "lpip")``,
    0-based, with each block's label (``names(G$ts)``). ``compact_design`` never sets ``drop``; the fit sets
    it to the columns hgam's rank pivot removes (0-based, in the full layout), as bam's ``G$drop``."""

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
        """The number of coefficients the fit carries: ``n_coef`` less the ``drop`` columns."""
        return self.n_coef - (0 if self.drop is None else len(self.drop))

    def dense_rows(self, rows: slice, out: np.ndarray | None = None) -> np.ndarray:
        """The model matrix at data rows ``rows``, without the ``drop`` columns, in coefficient order.

        Not an mgcv function: each term's rows are gathered from its marginals at their index (a single
        marginal's indexed rows, or the row-wise Kronecker product of a tensor's, first marginal slowest, as
        ``tensorXj`` forms them) and mapped through the term's constraint, ``X Z = (Z' X')'`` by
        :func:`~hgam.engine.discrete_ops.ztb`; columns go to ``lpip``'s positions.

        The result is built transposed, one contiguous row per coefficient, and returned as its (rows by
        width) transpose view, so each term writes a contiguous run. ``out``, when given, is a
        ``(width, m)`` buffer with ``m`` at least the number of rows; it is reused instead of allocated.
        """
        k = self.k[rows]
        n = k.shape[0]
        if out is None:
            out = np.empty((self.width, n), dtype=np.float64)
        elif out.shape[0] != self.width or out.shape[1] < n:
            raise ValueError(f"dense_rows: out is {out.shape}; need ({self.width}, >= {n}).")
        out_t = out[:, :n]
        for term in self._gather_plan:
            dest = out_t[term.run] if term.run is not None else None
            margins = term.margins_t
            block = margins[0][:, k[:, term.columns[0]]]
            for j in range(1, len(margins)):
                margin = margins[j][:, k[:, term.columns[j]]]
                if dest is not None and term.qc == 0 and j == len(margins) - 1:
                    # The last factor of an unconstrained tensor goes straight into its rows of out.
                    product = (block.shape[0], margin.shape[0], n)
                    np.multiply(block[:, None, :], margin[None, :, :], out=dest.reshape(product))
                    block = None
                    break
                block = (block[:, None, :] * margin[None, :, :]).reshape(-1, n)
            if block is None:
                continue
            if len(margins) > 1 and term.qc != 0:
                block = ztb(block, term.v, term.qc, block.shape[0])
            if dest is not None:
                dest[...] = block
            else:
                out_t[term.target] = block[term.mask]
        return out_t.T

    @functools.cached_property
    def _gather_plan(self) -> tuple["_GatherTerm", ...]:
        """Per term, what :meth:`dense_rows` needs that does not depend on the rows: each marginal transposed
        and contiguous (a gather along its second axis then reads whole rows), its index column, and where
        its kept columns go (a slice when they are one run)."""
        keep = np.ones(self.n_coef, dtype=bool)
        if self.drop is not None:
            keep[np.asarray(self.drop, dtype=np.intp)] = False
        position = np.cumsum(keep) - 1  # full-layout coefficient -> column of the result
        plan = []
        for first, d, v, qc, lpip in zip(self.ts, self.dt, self.v, self.qc, self.lpip, strict=True):
            mask = keep[lpip]
            target = position[lpip[mask]]
            one_run = target.size > 0 and bool(mask.all()) and bool(np.all(np.diff(target) == 1))
            plan.append(
                _GatherTerm(
                    margins_t=tuple(np.ascontiguousarray(self.X[q].T) for q in range(first, first + d)),
                    columns=tuple(int(self.ks[q, 0]) for q in range(first, first + d)),
                    v=v,
                    qc=int(qc),
                    mask=mask,
                    target=target,
                    run=slice(int(target[0]), int(target[-1]) + 1) if one_run else None,
                )
            )
        return tuple(plan)

    def cross_products(
        self, w: np.ndarray, wz: np.ndarray, block_bytes: int = BLOCK_BYTES
    ) -> tuple[np.ndarray, np.ndarray]:
        """``X'WX`` and ``X'(w z)`` over blocks of data rows, each block's dense rows from :meth:`dense_rows`.

        Not mgcv's path: ``bgam.fitd`` calls ``XWXd`` / ``XWyd``
        (:func:`~hgam.engine.discrete_ops.xwxd`), which accumulate over unique index pairs. Where most pairs
        are unique, as on the large-frame benchmark, NumPy cannot fuse those passes as mgcv's C does, and the
        dense BLAS product of gathered rows is faster (``docs/findings/0003-large-frame.md``, "Slice 3c
        attempt"; Jonathan's option (d) on PR #89). Only the summation order differs from the full dense
        product. Two buffers of at most ``block_bytes`` each (the rows and the weighted rows) are allocated
        once per call and reused for every block, not the n-row model matrix. With non-negative ``w``,
        ``X'WX`` is ``dsyrk`` of ``sqrt(w) X`` (one triangle, mirrored); otherwise the general product.
        """
        w = np.asarray(w, dtype=np.float64)
        wz = np.asarray(wz, dtype=np.float64)
        n, p = self.k.shape[0], self.width
        step = min(n, max(1, block_bytes // (8 * max(p, 1))))
        xx = np.zeros((p, p), dtype=np.float64)
        xy = np.zeros(p, dtype=np.float64)
        rows_buf = np.empty((p, step), dtype=np.float64)
        weighted_buf = np.empty((p, step), dtype=np.float64)
        # Non-negative weights (every IRLS weight): X'WX = A'A with A = sqrt(W) X, by dsyrk, which forms one
        # triangle, half the flops of the general product.
        symmetric = bool(np.all(w >= 0.0))
        sw = np.sqrt(w) if symmetric else w
        for start in range(0, n, step):
            rows = slice(start, min(start + step, n))
            m = rows.stop - rows.start
            xb_t = self.dense_rows(rows, out=rows_buf).T  # width by m
            a_t = np.multiply(xb_t, sw[rows], out=weighted_buf[:, :m])
            if symmetric:
                xx = dsyrk(1.0, a_t, beta=1.0, c=xx, trans=0, overwrite_c=1)
            else:
                xx += a_t @ xb_t.T
            xy += xb_t @ wz[rows]
        if symmetric:
            xx = np.triu(xx) + np.triu(xx, 1).T
        return xx, xy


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
    reduces (``pivot_design``) carries fewer coefficients than ``n_coef``; that is the caller's to refuse.
    ``index``, when the caller already has :func:`~hgam.frontend.discrete.discrete_index` of the same model,
    data and response, is used instead of computing it again.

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
