"""Wood (2011) Appendix B — the rank-robust generalized determinant `|S|+`.

``docs/PLAN_mgcv_parity_engine.md`` slice 5c localised the `sp`-dependent REML
criterion discrepancy found on slice 5b's N=4 structure (ADR-208's amendment)
to `gam_reml.reml_score_general`'s `log|S|+` term: it forms `S = sum_j
lambda_j S_j`, eigendecomposes the SUM, and cuts the null space at a fixed
relative tolerance of ``1e-10``. When the `lambda`'s span many decades that
cut misreads the true (lambda-independent) null space of the model, and the
score moves discretely as eigenvalues are misclassified — Wood's own
"numerical zero leakage" (Section 3.1).

This module builds Wood's Appendix B similarity-transform algorithm, which
determines the rank of ``S = sum_j lambda_j S_j`` from the STRUCTURE of the
individual blocks rather than from a single eigenvalue cut on their weighted
sum, and is provably invariant to how the ``lambda_j`` are scaled relative to
one another. It replaces the null-space cut ONLY — the fitter
(:mod:`gam_fit`), the penalized deviance and the `log|X'WX+S|` term are
untouched (measured separately, ``docs/RECALIBRATION_mgcv_parity_2026-08-25.md``
Section 1.2: naive `slogdet` tracks a diagonally-preconditioned Cholesky
closely even at the worst conditioning reached, because `X'WX+S` is full rank
and positive definite — unlike the generalised determinant, it has no
null-space decision to get wrong).

**Scope, per the PLAN.** Build the whole of Appendix B — the similarity
transform, the accumulated orthogonal transform, the pivoted-QR determinant
AND the stable square root ``E`` (``E^T E = S``) — but wire only the
determinant into the REML score. ``E`` and the accumulated transform are
built and tested on their own terms (never through the score) so that a
later adoption of the reparameterisation through the fitter (needed if PIRLS
ever moves to Newton's method for a non-canonical link, Wood Section 3.3)
starts from a component already known correct, rather than from an
orientation bug hiding behind an invariant (`log|S|+` is insensitive to a
transposed similarity transform — see the ``EtE`` test below and mutation 6
in the ADR).

mgcv counterpart: ``get_stableS`` (gdi.c, mgcv 1.9-4), which ``gam.reparam`` (gam.fit3.r) calls. The loop was
first written from the paper. Up to 0.4.0 it dropped the block between the directions resolved at one step and
those left for the next (``U_r' S_gamma U_n``, mgcv's "upper right component B"). A dominant penalty's own
small eigenvalues can be no larger than a subordinate penalty's large ones, so that block is not negligible:
on ``make_fixtures.R`` section 9's ``sz`` fit with ``select=TRUE`` it moved two entries of ``d log|S|+ / d
rho`` by 0.054 (4.038 for 3.985). The transformed ``S`` and the transformed penalties are now kept whole, as
mgcv keeps them, and the determinant and its two derivatives are taken from those
(``tests/test_gam_rho_derivatives.py``, section 75d).

Wood, S.N. (2011), *JRSS-B* 73(1), 3-36, "Fast stable restricted maximum
likelihood and marginal likelihood estimation of semiparametric generalized
linear models", Section 3.1 and Appendix B.
"""

from dataclasses import dataclass

import numpy as np
import scipy.linalg

from hgam.errors import HgamValidationError

__all__ = [
    "AppendixBResult",
    "appendix_b_transform",
    "dlogdet_s_plus_drho",
    "logdet_s_plus",
]

_TINY = 1e-300
"""Floor to avoid a zero-Frobenius-norm block dividing by zero — the same
role as the existing `max(largest, 1e-300)` floor in `gam_reml.py`, not a
rank-decision tolerance."""


def _pivoted_qr_logdet(matrix: np.ndarray) -> float:
    """``log|matrix|`` by pivoted QR — Wood's stated choice for this step,
    because "alternative methods (Choleski or symmetric eigen) would require
    an additional pre-conditioning step" (Appendix B) — QR "operates on
    columns without mixing them", which preserves the separation the
    similarity-transform iteration built. Assumes ``matrix`` is the
    already-resolved, genuinely full-rank block the iteration hands this
    function; a singular or near-singular input here would be an algorithm
    defect upstream, not something for this helper to guard against."""
    if matrix.shape[0] == 0:
        return 0.0
    _q, r, _piv = scipy.linalg.qr(matrix, pivoting=True)
    return float(np.sum(np.log(np.abs(np.diag(r)))))


def _pivoted_qr_inverse(matrix: np.ndarray) -> np.ndarray:
    """``matrix^-1`` by pivoted QR, as ``qr_ldet_inv`` (gdi.c) forms it beside the determinant."""
    if matrix.shape[0] == 0:
        return np.zeros((0, 0), dtype=np.float64)
    q, r, piv = scipy.linalg.qr(matrix, pivoting=True)
    out = np.empty_like(matrix)
    out[piv] = scipy.linalg.solve_triangular(r, q.T)
    return (out + out.T) / 2.0


@dataclass(frozen=True)
class AppendixBResult:
    """Everything Appendix B produces, so ``E`` and the accumulated
    transform can be tested independently of the score that (for now) uses
    only :attr:`logdet_s_plus`.

    Attributes:
        logdet_s_plus: ``log|S|+`` — the generalized determinant over the
            structurally-determined positive eigenspace of
            ``S = sum_j lambda_j S_j``.
        rank: the dimension of that positive eigenspace (``r`` accumulated
            across every iteration of the algorithm).
        s: ``(rank, rank)``, the similarity-transformed ``S`` (``get_stableS``'s ``S``).
        blocks: each penalty transformed the same way, ``(rank, rank)``, zero past the directions it was
            dominant in (``get_stableS``'s ``rS``, here as ``rS rS'``).
        e: the stable square root, shape ``(rank, q)`` where ``q`` is the
            common dimension of the supplied blocks, satisfying
            ``E^T @ E == S`` restricted to its positive eigenspace (to
            floating-point precision) — built per Appendix B's similarity
            transform, **not adopted by the fitter in this slice** (PLAN
            5c scope: "wire only the determinant").
    """

    logdet_s_plus: float
    rank: int
    s: np.ndarray
    blocks: tuple[np.ndarray, ...]
    e: np.ndarray

    def dlogdet(self, lambdas: np.ndarray) -> np.ndarray:
        """``lambda_j tr(S^-1 S_j)``: ``get_stableS``'s ``det1``."""
        s_inv = _pivoted_qr_inverse(self.s)
        return np.array([lam * float(np.sum(s_inv * b)) for lam, b in zip(lambdas, self.blocks, strict=True)])

    def d2logdet(self, lambdas: np.ndarray) -> np.ndarray:
        """``delta_jk det1_j - lambda_j lambda_k tr(S^-1 S_j S^-1 S_k)``: ``get_stableS``'s ``det2``."""
        s_inv = _pivoted_qr_inverse(self.s)
        a = [lam * (s_inv @ b) for lam, b in zip(lambdas, self.blocks, strict=True)]
        out = np.array([[-float(np.sum(aj * ak.T)) for ak in a] for aj in a]).reshape(len(a), len(a))
        out[np.diag_indices(len(a))] += [float(np.trace(aj)) for aj in a]
        return (out + out.T) / 2.0


def _dominant_split(
    active: list[int],
    s_bar: dict[int, np.ndarray],
    lambdas: np.ndarray,
) -> tuple[list[int], list[int]]:
    """Wood Appendix B step 2: split ``active`` into the dominant set
    ``alpha`` and the subordinate set ``gamma_prime`` by comparing each
    block's own scale ``Omega_i = ||S_bar_i||_F * lambda_i`` against
    ``epsilon * max(Omega)``, ``epsilon`` the CUBE ROOT of machine
    precision — Wood's own stated choice, not a fitted constant (mutation 3
    in the ADR's protocol tests using plain machine epsilon instead)."""
    eps_cube_root = np.finfo(np.float64).eps ** (1.0 / 3.0)
    omega = {i: float(np.linalg.norm(s_bar[i], "fro")) * lambdas[i] for i in active}
    max_omega = max(omega.values())
    alpha = [i for i in active if omega[i] >= eps_cube_root * max_omega]
    gamma_prime = [i for i in active if omega[i] < eps_cube_root * max_omega]
    return alpha, gamma_prime


def _formal_rank(
    alpha: list[int],
    s_bar: dict[int, np.ndarray],
    dim: int,
    rank_eps_power: float,
) -> int:
    """Wood Appendix B step 3: the eigenvalues of the alpha-dominant blocks'
    OWN Frobenius-normalized sum give the formal rank ``r`` of the currently
    active subspace — count eigenvalues exceeding ``eps_tilde`` times the
    dominant one, ``eps_tilde = eps**rank_eps_power`` with
    ``rank_eps_power`` in Wood's stated ``[0.7, 0.9]`` (mutation 4 in the
    ADR's protocol tests a fixed ``1e-10`` here instead — the shipped
    defect this whole module exists to replace)."""
    normalized_sum = np.zeros((dim, dim), dtype=np.float64)
    for i in alpha:
        normalized_sum = normalized_sum + s_bar[i] / max(float(np.linalg.norm(s_bar[i], "fro")), _TINY)
    eigenvalues = np.linalg.eigvalsh(normalized_sum)
    largest = float(eigenvalues.max()) if eigenvalues.size else 0.0
    eps_tilde = np.finfo(np.float64).eps ** rank_eps_power
    return int(np.sum(eigenvalues > max(largest, _TINY) * eps_tilde))


def appendix_b_transform(
    blocks: tuple[np.ndarray, ...],
    lambdas: np.ndarray,
    *,
    prestep_eps_power: float = 0.8,
    rank_eps_power: float = 0.8,
) -> AppendixBResult:
    """Wood (2011) Appendix B: the similarity-transform determinant of
    ``S = sum_j lambda_j blocks[j]``, robust to badly-scaled ``lambda``.

    Args:
        blocks: one ``(q, q)`` symmetric PSD penalty block per smoothing
            parameter, all in the same ``q``-dimensional coordinate system
            (``gam_reml_optimize``'s own convention — already padded to the
            full design width).
        lambdas: one positive smoothing parameter per block, ``(len(blocks),)``.
        prestep_eps_power: the machine-epsilon power used to separate
            genuinely-zero eigenvalues of the AVERAGE normalized block from
            positive ones in the pre-step (Appendix B: "S not formally full
            rank"). Not tuned to any measured case — a value in the same
            ``[0.7, 0.9]`` family Wood names for the in-loop rank cut
            (:func:`_formal_rank`), because both are the same kind of
            decision: is this eigenvalue numerically indistinguishable from
            zero relative to the largest one.
        rank_eps_power: passed to :func:`_formal_rank` each iteration.

    Returns:
        :class:`AppendixBResult`.

    Raises:
        HgamValidationError: if ``blocks`` is empty, blocks are not all
            square of the same size, or ``lambdas`` has the wrong length or
            a non-positive entry.
    """
    if not blocks:
        raise HgamValidationError("appendix_b_transform: blocks must be non-empty.")
    q = blocks[0].shape[0]
    for b in blocks:
        if b.shape != (q, q):
            raise HgamValidationError(
                f"appendix_b_transform: all blocks must be square and equal-sized; "
                f"got shapes {[b.shape for b in blocks]}."
            )
    lambdas = np.asarray(lambdas, dtype=np.float64)
    if lambdas.shape != (len(blocks),):
        raise HgamValidationError(
            f"appendix_b_transform: lambdas has shape {lambdas.shape}, expected "
            f"({len(blocks)},) to match blocks."
        )
    if np.any(lambdas <= 0.0):
        raise HgamValidationError("appendix_b_transform: every lambda must be positive.")

    m = len(blocks)

    # Pre-step: S may not be formally full rank even at the model level (a
    # null space shared by every block, independent of lambda). Symmetric
    # eigendecomposition of the UNWEIGHTED, Frobenius-normalized average
    # isolates it; U_plus spans the complement.
    average = np.zeros((q, q), dtype=np.float64)
    for b in blocks:
        average = average + b / max(float(np.linalg.norm(b, "fro")), _TINY)
    avg_eigenvalues, avg_eigenvectors = np.linalg.eigh(average)
    prestep_tol = float(avg_eigenvalues.max()) * np.finfo(np.float64).eps ** prestep_eps_power
    u_plus = avg_eigenvectors[:, avg_eigenvalues > max(prestep_tol, _TINY)]
    q0 = u_plus.shape[1]

    s_bar: dict[int, np.ndarray] = {i: u_plus.T @ blocks[i] @ u_plus for i in range(m)}
    active = list(range(m))

    # get_stableS's S, Qf and rS, in the pre-step's coordinates. Directions [0:k) are resolved; [k:q0) are
    # still active and are rotated in place at each step, in S and in every penalty not yet dealt with.
    s_new = np.zeros((q0, q0), dtype=np.float64)
    q_accum = np.eye(q0, dtype=np.float64)
    blocks_new = {i: s_bar[i].copy() for i in range(m)}
    k = 0
    dim = q0

    while True:
        alpha, gamma_prime = _dominant_split(active, s_bar, lambdas)
        r = _formal_rank(alpha, s_bar, dim, rank_eps_power)

        if r == dim:
            # The active directions are full rank. After the first step the lower right block of S already
            # holds the remaining penalties' sum (U_n' S_gamma U_n, below).
            if k == 0:
                for i in active:
                    s_new = s_new + lambdas[i] * s_bar[i]
            k += dim
            break

        # Step 5: eigendecompose the dominant terms' lambda-weighted sum, eigenvalues descending, so the first
        # r columns of U are the directions it resolves.
        s_dominant = np.zeros((dim, dim), dtype=np.float64)
        for i in alpha:
            s_dominant = s_dominant + lambdas[i] * s_bar[i]
        ev, u = np.linalg.eigh(s_dominant)
        ev, u = ev[::-1], u[:, ::-1]
        u_n = u[:, r:]

        # Steps 6-7. S' = [[D_r + U_r' S_g U_r, U_r' S_g U_n], [., U_n' S_g U_n]] with S_g the subordinate
        # terms' sum, kept whole: the off-diagonal block is not small beside the smallest entries of D_r.
        s_subordinate = np.zeros((dim, dim), dtype=np.float64)
        for i in gamma_prime:
            s_subordinate = s_subordinate + lambdas[i] * s_bar[i]
        s_new[:k, k:] = s_new[:k, k:] @ u
        s_new[k:, :k] = s_new[:k, k:].T
        s_new[k:, k:] = u.T @ s_subordinate @ u
        s_new[np.arange(k, k + r), np.arange(k, k + r)] += ev[:r]
        q_accum[:, k:] = q_accum[:, k:] @ u
        for i in active:
            block = blocks_new[i]
            block[:, k:] = block[:, k:] @ u
            block[k:, :] = u.T @ block[k:, :]
            if i in alpha:  # no weight outside the directions it resolved, by construction
                block[k + r :, :] = 0.0
                block[:, k + r :] = 0.0

        k += r
        dim -= r
        if not gamma_prime or dim == 0:
            # Nothing left to process: the remaining `dim` directions are the model's TRUE null space (no
            # active block has any weight there), contributing 0 to log|S|+.
            break
        s_bar = {i: u_n.T @ s_bar[i] @ u_n for i in gamma_prime}
        active = gamma_prime

    rank = k
    s_new = s_new[:rank, :rank]
    s_new = (s_new + s_new.T) / 2.0
    logdet = _pivoted_qr_logdet(s_new)
    # gam.reparam's E: a Cholesky root of the diagonally preconditioned S', mapped back through the transform
    # and the pre-step to the original coordinates.
    if rank:
        d = np.sqrt(np.abs(np.diag(s_new)))
        d = np.where(d == 0.0, 1.0, d)
        root = np.linalg.cholesky(s_new / np.outer(d, d)).T * d
    else:
        root = np.zeros((0, 0), dtype=np.float64)
    e = root @ (u_plus @ q_accum[:, :rank]).T

    return AppendixBResult(
        logdet_s_plus=logdet,
        rank=rank,
        s=s_new,
        blocks=tuple(blocks_new[i][:rank, :rank] for i in range(m)),
        e=e,
    )


def logdet_s_plus(blocks: tuple[np.ndarray, ...], lambdas: np.ndarray) -> float:
    """``log|S|+`` alone — the one quantity :mod:`gam_reml` wires in.

    A thin wrapper over :func:`appendix_b_transform` for call sites that
    don't need ``E`` or the rank.
    """
    return appendix_b_transform(blocks, lambdas).logdet_s_plus


def dlogdet_s_plus_drho(blocks: tuple[np.ndarray, ...], lambdas: np.ndarray) -> np.ndarray:
    """``d(log|S|+)/drhoⱼ = λⱼ tr(S⁺Sⱼ)`` — PLAN slice 7d, the fourth term of
    the analytic REML gradient (``docs/PLAN_mgcv_parity_engine.md``, "Part 1").

    The standard generalized-determinant derivative identity (Wood 2011's own
    statement, quoted in the PLAN slice), with ``S⁺`` the Moore-Penrose
    pseudoinverse of ``S = Σⱼ λⱼblocks[j]`` restricted to its positive
    eigenspace: ``get_stableS``'s ``det1`` (gdi.c), from the transformed ``S`` and penalties
    (:meth:`AppendixBResult.dlogdet`), never from an eigen-cut of the raw summed ``S`` at a fixed tolerance,
    which is the leakage this module exists to keep out of the score.

    Args:
        blocks: as :func:`appendix_b_transform`.
        lambdas: as :func:`appendix_b_transform`.

    Returns:
        ``(len(blocks),)`` — one ``d(log|S|+)/drhoⱼ`` per block, natural-log
        ``rho`` (matching :mod:`~hgam.engine.gam_derivatives`'s own
        convention, ``rhoⱼ = log(λⱼ)``).
    """
    return appendix_b_transform(blocks, lambdas).dlogdet(np.asarray(lambdas, dtype=np.float64))
