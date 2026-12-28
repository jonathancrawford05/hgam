"""mgcv's identifiability side conditions: ``gam.side`` and what it calls (mgcv.r), mgcv 1.9-4.

``gam.setup`` runs :func:`gam_side` on the list of smooths before it assembles ``G$X``. For each smooth it
collects the smooths of fewer variables (or earlier ones of as many) that share a covariate, and deletes the
columns that depend on them. The dependence is tested on the design augmented with a square root of the
penalties (``with.pen = TRUE``, the default since 1.9-2; ``FALSE`` before, which hgam does not offer,
ADR 0006), so what goes is a direction that neither the data nor any penalty touches. The coefficient is then
absent from the model: from its column count, from ``initial.spg``'s balance and from ``predict``.

What is redundant between smooths ``gam.side`` does not compare (a bare ``s(x)`` beside ``s(x, by = f)``,
whose names differ) stays in ``G$X`` and is left to :mod:`hgam.engine.gam_rank_pivot`, as mgcv leaves it to
``gdi1``.
"""

from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import lapack

from hgam.engine.gam_term_spec import ModelSpec, TermSpec
from hgam.errors import HgamComputationError, HgamNotImplementedError, HgamValidationError

if TYPE_CHECKING:
    from hgam.engine.gam_model import ModelDesign

__all__ = ["augment_smx", "fix_dependence", "gam_side", "mroot"]

_TOL = float(np.sqrt(np.finfo(np.float64).eps))
"""``gam.setup``'s ``tol = .Machine$double.eps^.5``."""

_NOT_CONSTRAINED = frozenset({"re", "fs", "sz"})
"""Bases whose constructors set ``side.constrain <- FALSE`` (smooth.r): never cut, and never compared with."""

_NOT_SMOOTHS = frozenset({"parametric", "numeric"})


def mroot(a: np.ndarray, rank: int | None = None) -> np.ndarray:
    """mgcv counterpart: ``mroot`` (mgcv.r), ``method = "chol"``, mgcv 1.9-1 (unchanged in 1.9-4).

    ``B`` with ``B B' = A`` for a symmetric non-negative definite ``A``, ``rank`` columns (``rank(A)`` when
    ``rank`` is not given). ``chol(A, pivot = TRUE, tol = 0)`` is LAPACK's ``dpstrf`` with ``TOL = 0``, called
    here through SciPy: the pivoted Cholesky stops at the first non-positive pivot, which sets the
    rank. As in mgcv the trailing block is zeroed, the columns are put back in their original
    order and the first ``rank`` rows are transposed."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise HgamValidationError(f"mroot: a square matrix is required, got shape {a.shape}.")
    # all.equal(A, t(A)): mean relative difference against tolerance 1.5e-8 (PR #23 review nit).
    if np.sum(np.abs(a - a.T)) > 1.5e-8 * np.sum(np.abs(a)):
        raise HgamValidationError("mroot: supplied matrix not symmetric.")
    p = a.shape[0]
    u, piv, r, info = lapack.dpstrf(a, tol=0.0, lower=0)
    if info < 0:
        raise HgamComputationError(f"mroot: dpstrf argument {-info} was illegal.")
    u = np.triu(u)
    if r < p:
        u[r:, r:] = 0.0
    order = np.argsort(piv - 1)
    return np.ascontiguousarray(u[:, order][: r if rank is None else rank, :].T)


def _pivoted_qr(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """R's ``qr(a, LAPACK = TRUE)``: ``dgeqp3``'s packed factor, its ``tau`` and the 0-based pivot."""
    qr, piv, tau, _, info = lapack.dgeqp3(a)
    if info != 0:
        raise HgamComputationError(f"gam_side: dgeqp3 returned info = {info}.")
    return qr, tau, piv - 1


def fix_dependence(x1: np.ndarray, x2: np.ndarray, tol: float = _TOL) -> np.ndarray:
    """mgcv counterpart: ``fixDependence`` (mgcv.r), mgcv 1.9-4, with ``rank.def = 0`` and ``strict = FALSE``.

    The 0-based columns of ``x2`` to delete so that the rest is of full rank given ``x1``, in pivot order;
    empty when there are none."""
    qr1, tau1, _ = _pivoted_qr(x1)
    r11 = abs(float(qr1[0, 0]))
    _, work, _ = lapack.dormqr("L", "T", qr1, tau1, x2, -1)
    qtx2, _, info = lapack.dormqr("L", "T", qr1, tau1, x2, int(work[0]))
    if info != 0:
        raise HgamComputationError(f"gam_side: dormqr returned info = {info}.")
    qr2, _, pivot = _pivoted_qr(qtx2[x1.shape[1] :, :])
    rows = min(qr2.shape)
    big_r = np.abs(np.triu(qr2[:rows, :]))
    r0 = rows
    while r0 > 0 and float(np.mean(big_r[r0 - 1 : rows, r0 - 1 : rows])) < r11 * tol:
        r0 -= 1  # "compute rank def"
    return np.asarray(pivot[r0:rows], dtype=np.intp)


def augment_smx(x: np.ndarray, penalties: list[np.ndarray], first: int, n_penalised: int) -> np.ndarray:
    """mgcv counterpart: ``augment.smX`` (mgcv.r), mgcv 1.9-4, for a smooth whose constraint is absorbed.

    ``x`` with ``n_penalised`` rows below it (``np``, the coefficients of all smooths), which hold a square
    root of the smooth's penalties, each scaled to the size of the design, at the smooth's own rows from
    ``first``."""
    n, p = x.shape
    out = np.zeros((n + n_penalised, p), dtype=np.float64, order="F")
    out[:n] = x
    if not penalties:
        return out
    ind = np.mean(np.abs(penalties[0]), axis=0) != 0.0
    size_x = float(np.mean(np.abs(x[:, ind]))) ** 2
    total = np.zeros((p, p), dtype=np.float64)
    for s in penalties:
        ind = np.mean(np.abs(s), axis=0) != 0.0
        total += s * (size_x / float(np.mean(np.abs(s[np.ix_(ind, ind)]))))
    out[n + first : n + first + p] = mroot(total, rank=p).T
    return out


def _names(term: TermSpec) -> tuple[str, ...]:
    """``gam.side``'s ``vn``: the covariates, each with the by variable and a factor by's level pasted on."""
    if term.by_factor is not None:
        return tuple(f"{v}{term.by_factor}{term.by_level}" for v in term.variables)
    if term.by is not None:
        return tuple(f"{v}{term.by}" for v in term.variables)
    return tuple(term.variables)


def gam_side(model: ModelSpec, design: "ModelDesign") -> tuple["ModelDesign", tuple[tuple[int, ...], ...]]:
    """mgcv counterpart: ``gam.side`` (mgcv.r), mgcv 1.9-4, with ``with.pen = TRUE``.

    Takes the assembled design (``gam.setup`` calls it on the smooths before it binds them, null space
    penalties of ``select = TRUE`` included) and returns it without the deleted columns, with one tuple per
    term of ``model.terms``: the columns deleted from that term, 0-based in its own layout
    (``attr(sm, "del.index")``). The same object comes back when nothing is deleted. The intercept is always
    in ``Xp``, as hgam's designs hold one.

    A penalty left with no non-zero element is dropped with its smoothing parameter, as mgcv does. Not ported:
    the deletion of columns from a ``t2`` term, whose prediction parameterisation mgcv cuts separately
    (``Xp``), and the warning for repeated smooths of one variable, which ``gam()`` refuses."""
    x = design["x"]
    n = x.shape[0]
    blocks = design["term_blocks"]
    smooths = [i for i, t in enumerate(model.terms) if t.basis not in _NOT_SMOOTHS]
    names = {i: _names(model.terms[i]) for i in smooths}
    none: tuple[tuple[int, ...], ...] = tuple(() for _ in model.terms)
    pasted = [v for i in smooths for v in names[i]]
    if len(set(pasted)) == len(pasted):
        return design, none  # "no repeats => no nesting"

    first_penalty = np.cumsum([0, *(b["n_penalties"] for b in blocks)])
    penalties: dict[int, list[np.ndarray]] = {}
    p_first: dict[int, int] = {}
    n_penalised = 0
    for i in smooths:
        sl = slice(blocks[i]["start"], blocks[i]["end"])
        own = range(int(first_penalty[i]), int(first_penalty[i + 1]))
        penalties[i] = [design["penalty_blocks"][j][sl, sl] for j in own]
        p_first[i] = n_penalised
        n_penalised += sl.stop - sl.start
    constrained = [i for i in smooths if model.terms[i].basis not in _NOT_CONSTRAINED]
    # Python's sort is stable: by dimension, and in the formula's order within one, as mgcv's two loops.
    ordered = sorted(constrained, key=lambda i: len(names[i]))

    augmented: dict[int, np.ndarray] = {}

    def augment(i: int) -> np.ndarray:
        if i not in augmented:  # kept from before any deletion, as mgcv keeps sm$Xa
            sl = slice(blocks[i]["start"], blocks[i]["end"])
            augmented[i] = augment_smx(x[:, sl], penalties[i], p_first[i], n_penalised)
        return augmented[i]

    deleted: dict[int, np.ndarray] = {}
    for position, i in enumerate(ordered):
        lower: list[int] = []
        for v in names[i]:
            lower += [j for j in ordered[:position] if v in names[j] and j not in lower]
        if not lower:
            continue
        intercept = np.zeros((n + n_penalised, 1), dtype=np.float64)
        intercept[:n] = 1.0
        ind = fix_dependence(np.hstack([intercept, *(augment(j) for j in lower)]), augment(i))
        if ind.size:
            if model.terms[i].basis == "t2":
                raise HgamNotImplementedError(
                    f"gam(): mgcv's gam.side (mgcv.r) deletes {ind.size} column(s) of "
                    f"{model.terms[i].label!r}, which depend on the other smooths of its covariates. That is "
                    "not ported for t2."
                )
            deleted[i] = ind
    if not deleted:
        return design, none

    drop = np.sort(np.concatenate([blocks[i]["start"] + ind for i, ind in deleted.items()]))
    keep = np.setdiff1d(np.arange(x.shape[1]), drop)
    new_penalties: list[np.ndarray] = []
    new_blocks = []
    for i, block in enumerate(blocks):
        cut = [
            np.ascontiguousarray(design["penalty_blocks"][j][np.ix_(keep, keep)])
            for j in range(int(first_penalty[i]), int(first_penalty[i + 1]))
        ]
        if i in deleted:
            cut = [s for s in cut if np.any(s != 0.0)]  # "drop the penalty": its rank is 0
        new_penalties += cut
        start, end = (int(np.searchsorted(keep, block[k])) for k in ("start", "end"))
        new_blocks.append({"label": block["label"], "start": start, "end": end, "n_penalties": len(cut)})
    return (
        {  # type: ignore[return-value]
            **design,
            "x": np.ascontiguousarray(x[:, keep]),
            "penalty_blocks": tuple(new_penalties),
            "term_blocks": tuple(new_blocks),
        },
        tuple(tuple(sorted(int(c) for c in deleted[i])) if i in deleted else () for i in range(len(blocks))),
    )
