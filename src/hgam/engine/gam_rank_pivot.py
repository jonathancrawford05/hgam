"""Rank pivoting for structurally rank-deficient GAM designs (parity-engine Slice 9).

A smooth ``s(x)`` and a factor-``by`` smooth ``s(x, by=f)`` of the same covariate
share their linear null space: the sum over levels of the per-level linear terms equals
the main-effect linear term, and no penalty or datum identifies the split. The design
then has a direction ``v`` with ``S_lambda v = 0`` for every ``lambda`` and ``X v = 0``
(``rank(X) < p``, ADR-250). ``mgcv`` pivots the unidentified coefficient out of its
criterion, its edf and ``Vp``; before this module this engine inverted
``X'WX + S_lambda`` and took ``log|X'WX + S_lambda|`` through that direction.

**The construction.** Find the orthonormal directions ``V`` (``p x r``) with ``S V = 0``
and ``X V = 0``; choose ``r`` coefficients ``D`` such that ``V[D, :]`` is invertible
(greedy Gram-Schmidt row selection on ``V``, ties to the highest index); fit on the
remaining columns ``X[:, kept]`` and ``S_j[kept, kept]``.

**Why that is the same model.** Any ``beta`` can be moved along ``V`` until
``beta[D] = 0`` (``V[D, :]`` invertible), and the move changes neither ``X beta``
(``X V = 0``) nor ``beta' S_j beta`` (``S_j V = 0`` — ``V`` is in the null space of the
SUM of the normalised penalties, which are positive semi-definite, hence of each).
So the fitted function space, ``eta``, the penalty values and ``log|S|_+`` are
unchanged; only ``log|X'WX + S_lambda|`` becomes the determinant on the identified
subspace, which is what ``mgcv`` uses. ``eta``, ``edf_total`` and the ``Vp``-based
``se`` are pivot-invariant (measured: dropping each of eight different columns moved
``Vp`` se by < 1e-4 between choices); per-term edf is reported but depends on the
column dropped. The unconditional ``Vc`` is NOT pivot-invariant (eq. (7)'s ``V''``
term depends on the square root of ``V_beta``), so it is refused for a pivoted fit.
mgcv's own ``Vp`` has no zero row for the redundant coefficient; the zero row in
``vcov()`` is this engine's convention.

**Scope.** Structural rank loss only — a function of ``X`` and the penalties, never of
the weights. A weight-dependent loss (zero prior weights) is not handled here and still
trips the covariance guard in :mod:`~hgam.engine.gam_vcov`.

**Threshold.** The cut ``1e-10`` (relative to the largest singular value / eigenvalue)
is the one ADR-251 uses for the refusal this module replaces: deficient designs read
~1e-15 and identified ones >= 1e-3, so the cut sits in a gap of twelve orders and is
not tuned against any ``mgcv`` output.

**Without the n-row design.** Every decision here reads ``X`` only through the triangle ``R`` of
``X N = Q R`` for a ``p x q`` basis ``N``. :func:`pivot_kept` takes that as a callable, so a discrete fit
passes :meth:`~hgam.frontend.discrete_design.CompactDesign.r_factor`, which builds ``R`` from blocks of
rows (TSQR: the QR of the stacked block triangles is a QR of ``X N``, up to the signs of ``R``'s rows) and
never forms ``X``. The singular values of ``R`` are those of ``X N``, so the cut and the rank it gives are
the dense path's (``tests/test_discrete_rank_pivot.py``); the condition number is not squared, as it would
be through ``N' X'X N``.
"""

from collections.abc import Callable, Sequence

import numpy as np

from hgam.errors import HgamComputationError

__all__ = [
    "RANK_TOLERANCE",
    "XNFactor",
    "choose_pivot_columns",
    "dense_xn_factor",
    "directions_through",
    "pivot_kept",
    "pivot_out",
    "unidentified_directions",
]

RANK_TOLERANCE = 1.0e-10
"""Relative singular-value / eigenvalue cut (see module docstring)."""

type XNFactor = Callable[[np.ndarray], np.ndarray]
"""``N -> R`` with ``X N = Q R``, for a ``(p, q)`` basis ``N`` in the design's full column layout."""


def dense_xn_factor(x: np.ndarray) -> XNFactor:
    """The :data:`XNFactor` of an n-row design held in memory."""
    return lambda basis: np.linalg.qr(x @ basis, mode="r")


def unidentified_directions(x: np.ndarray, penalty_blocks: Sequence[np.ndarray]) -> np.ndarray:
    """Orthonormal ``(p, r)`` basis of ``{v : S_j v = 0 for all j, X v = 0}``.

    ``r = 0`` (a ``(p, 0)`` array) for an identified design. Depends on ``X`` and the
    penalty structure only — not on ``y``, the weights or the smoothing parameters.
    """
    return directions_through(penalty_blocks, dense_xn_factor(x), x.shape[1])


def directions_through(penalty_blocks: Sequence[np.ndarray], xn_factor: XNFactor, p: int) -> np.ndarray:
    """:func:`unidentified_directions` with ``X`` read through ``xn_factor``."""
    s_total = np.zeros((p, p), dtype=np.float64)
    for block in penalty_blocks:
        s_total += block / max(float(np.linalg.norm(block, ord=2)), 1.0e-300)
    eigvals, eigvecs = np.linalg.eigh((s_total + s_total.T) / 2.0)
    scale = max(float(eigvals[-1]), 1.0e-300)
    null_basis = eigvecs[:, eigvals <= RANK_TOLERANCE * scale]
    q = null_basis.shape[1]
    if q == 0:
        return np.zeros((p, 0), dtype=np.float64)
    # X N = Q R: the SVD of the small q-column triangle R has the singular values of X N
    # without squaring its condition number (X'X would put a deficient direction at the
    # eps floor, where no relative cut can separate it).
    r_factor = xn_factor(null_basis)
    _, sv, vt = np.linalg.svd(r_factor, full_matrices=True)
    sv_max = max(float(sv[0]) if sv.size else 0.0, 1.0e-300)
    rank = int(np.count_nonzero(sv > RANK_TOLERANCE * sv_max))
    return np.asarray(null_basis @ vt[rank:].T, dtype=np.float64)


def choose_pivot_columns(directions: np.ndarray) -> tuple[int, ...]:
    """The ``r`` coefficient indices to eliminate, chosen so ``V[D, :]`` is invertible
    and the choice is REPRODUCIBLE.

    Greedy Gram-Schmidt row selection: take the row of ``V`` with the largest residual
    norm, project its direction out of every row, repeat ``r`` times. **Near-ties are
    broken to the highest column index.** Two tier-3 runs of identical code on the same
    oracle digest eliminated different columns (21 and 28) when this was a plain
    column-pivoted QR: the compared rows have exactly equal norms in exact arithmetic
    (the by-level smooths are exchangeable), so which one wins was decided by rounding
    noise that differs between machines. A pivot decided by noise makes per-term edf
    and ``Vc`` irreproducible. Rows within ``sqrt(eps)`` of the maximum count as tied:
    rounding noise in an eigenvector is ~1e-15..1e-13 and genuinely different rows
    differ by far more, so the cut sits between them (derived, not tuned against any
    ``mgcv`` output). Returned sorted.
    """
    r = directions.shape[1]
    if r == 0:
        return ()
    tie = float(np.sqrt(np.finfo(np.float64).eps))
    residual = np.array(directions, dtype=np.float64, copy=True)
    chosen: list[int] = []
    for _ in range(r):
        norms = np.linalg.norm(residual, axis=1)
        norms[chosen] = -1.0
        best = float(norms.max())
        if best <= 0.0:
            raise HgamComputationError(
                "choose_pivot_columns: the unidentified directions are linearly dependent."
            )
        j = int(np.flatnonzero(norms >= (1.0 - tie) * best).max())
        chosen.append(j)
        u = residual[j] / float(np.linalg.norm(residual[j]))
        residual = residual - np.outer(residual @ u, u)
    return tuple(sorted(chosen))


def pivot_out(
    x: np.ndarray, penalty_blocks: Sequence[np.ndarray]
) -> tuple[np.ndarray, tuple[np.ndarray, ...], tuple[int, ...]]:
    """Eliminate the unidentified coefficients.

    Returns ``(x_kept, penalty_blocks_kept, kept)`` where ``kept`` are the retained
    column indices (all of them when the design is identified, in which case the inputs
    are returned unchanged).

    Raises:
        HgamComputationError: if the reduced design is still rank deficient — the
            selected rows did not span the null directions, which would mean the
            construction's invariant failed.
    """
    p = x.shape[1]
    kept = pivot_kept(penalty_blocks, dense_xn_factor(x), p)
    if len(kept) == p:
        return x, tuple(penalty_blocks), kept
    idx = np.asarray(kept, dtype=np.intp)
    x_kept = np.ascontiguousarray(x[:, idx])
    blocks_kept = tuple(np.ascontiguousarray(b[np.ix_(idx, idx)]) for b in penalty_blocks)
    return x_kept, blocks_kept, kept


def pivot_kept(penalty_blocks: Sequence[np.ndarray], xn_factor: XNFactor, p: int) -> tuple[int, ...]:
    """The column indices :func:`pivot_out` retains, with ``X`` (``p`` columns) read only through
    ``xn_factor`` (module docstring, "Without the n-row design"). All of them for an identified design.

    The check that the reduced design is identified embeds the reduced null-space basis in the full
    layout (zero rows at the eliminated columns), since ``X[:, kept] N = X (E N)``.

    Raises:
        HgamComputationError: as :func:`pivot_out`.
    """
    v = directions_through(penalty_blocks, xn_factor, p)
    if v.shape[1] == 0:
        return tuple(range(p))
    dropped = set(choose_pivot_columns(v))
    kept = tuple(j for j in range(p) if j not in dropped)
    idx = np.asarray(kept, dtype=np.intp)
    blocks_kept = tuple(np.ascontiguousarray(b[np.ix_(idx, idx)]) for b in penalty_blocks)

    def embedded(basis: np.ndarray) -> np.ndarray:
        full = np.zeros((p, basis.shape[1]), dtype=np.float64)
        full[idx] = basis
        return xn_factor(full)

    remaining = directions_through(blocks_kept, embedded, len(kept)).shape[1]
    if remaining:
        raise HgamComputationError(
            f"pivot_out: {remaining} unidentified direction(s) remain after eliminating "
            f"columns {sorted(dropped)}; the pivot selection did not span the null space."
        )
    return kept
