"""``mgcv::bgam.fitd``'s performance iteration, ported — real-data readiness epic Slice R3,
Stage B (``docs/PLAN_gam_real_data_readiness.md`` §4, ADR-260 amendments 2-4).

**Claim sentence (ADR-193), written before the code.** *"Polaris
(:func:`bam_fitd`, a port of the iteration read from the ``mgcv`` **1.9.1**
``bgam.fitd`` / ``Sl.fitChol`` source, constants cited below) runs the performance
iteration — at each PIRLS step one Newton step on ``log(sp)`` of the fixed-weight Gaussian
REML criterion, step-halving on the penalised deviance, stop on the relative change in
penalised deviance — from a design ``X``, penalty blocks ``S``, response, family and
offset; ``mgcv`` (the pinned digest) runs it as ``bam(method="fREML", discrete=TRUE)``;
compared per iteration on ``log(sp)``, the linear predictor ``eta`` and the iteration
count, and at the end on ``edf_total`` and the ``Vp`` standard errors."*

**Provenance, per column.** The iteration quantities (``log(sp)``, ``eta``, iteration
count, ``edf``, ``se``) are INDEPENDENT *given the same design*: :func:`bam_fitd` takes
``X`` and ``S`` and nothing from ``mgcv``'s fit (its signature has no ``mgcv`` payload),
and ``mgcv`` is run on the formula. **But when the probe hands Polaris ``mgcv``'s own
``X`` and ``S``** (``scripts/bam_fitd_probe.R`` exports them through ``Xbd``), the design
is an ECHO and is labelled as such: that comparison isolates the *algorithm* from the
*design*. Whether Polaris can build the design ``bam`` builds is a separate comparison
(see "Finding" below), not this module's claim.

**Finding that shapes this module (tier 1 HYPOTHESIS until the tier-3 probe reads it).**
Fed ``gam``'s design, the same iteration lands 2.8e-3 from ``bam`` in ``eta`` on a
replicated Poisson cell where exact REML (``gam``) is 2.4e-3 away, so the *algorithm port
alone does not close the gap*. Fed ``bam``'s own ``X`` and ``S``, it lands 1.6e-6 away and
reproduces all 13 iterations' ``log(sp)`` to ~1e-5. The remainder is the **design**:
``bam(discrete=TRUE)`` builds its smooths on a padded frame (``discrete.mf`` pads each
variable's unique values with a seeded ``sample`` up to ``max(nr)`` rows — 1000 whenever an
offset or other parametric column has more unique values than any covariate), so the
sum-to-zero constraint, the penalty scale ``norm(X, "I")^2`` and the ``ti`` margin order all
differ from ``gam``'s. See ADR-260 amendment 4.

**Constants are ported, not tuned** (ADR-260 amendment 2, rule 3), each from
``gam.control()`` / ``bgam.fitd`` / ``Sl.fitChol``: ``epsilon = 1e-7``, ``maxit = 200``,
the step-halving cap ``30`` with ``stepr = 2``, the sp-step cap ``4`` (max absolute
``log(sp)`` step), the ``1e-7`` descent test on halving ``Nstep``, the eigenvalue floor
``max|eig| * sqrt(eps)`` on the Hessian, the convergence tolerance
``|reml| * sqrt(eps)`` below which a coordinate is not stepped, and ``0.1`` in the
deviance-change denominator.

**Supported subset (refused by name otherwise).** Poisson/log and binomial families (the
fixed-scale branch, ``scale > 0``), and gaussian/identity with its scale estimated (the
``scale <= 0`` branch with ``additive = TRUE``: ``log(phi)`` is appended to the ``log(sp)``
vector and stepped by ``Sl.fitChol`` with the rest; mgcv 1.9-4, ``make_fixtures.R`` section
36); Gamma/log with its scale estimated (the same branch with ``additive = FALSE``: the beta
step control is kept and ``X'WX``, ``X'Wz`` and ``qrx$y.norm2`` are re-formed at every
iteration, so ``Sl.fitChol``'s ``rss.bSb`` is the weighted working-response norm less
``beta'f``; mgcv 1.9-4, section 37), and quasipoisson/log and quasibinomial/logit on the same branch
(``mustart`` as for poisson and binomial; sections 38 and 39); ``gamma = 1``; no ``rho`` (AR1), no
linear map ``L`` on ``sp``. Other free-scale families, other quasi families and extended families are
different builds.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.linalg import eigh, lapack, solve_triangular

from hgam.engine.gam_family import Family
from hgam.engine.gam_initial_sp import initial_log10_lambda_from_xx_diag
from hgam.engine.parallel import ordered_map
from hgam.errors import HgamComputationError, HgamNotImplementedError, HgamValidationError
from hgam.frontend.discrete_design import CompactDesign

__all__ = [
    "BamFitdIteration",
    "BamFitdResult",
    "PenaltyBlockStructure",
    "bam_fitd",
    "penalty_block_structure",
]

MAXIT = 200
"""``gam.control()$maxit``."""
EPSILON = 1.0e-7
"""``gam.control()$epsilon`` — the relative penalised-deviance change that stops ``bgam.fitd``."""
_HALVING_CAP = 30
"""``bgam.fitd``'s ``kk < 30``."""
_STEPR = 2.0
"""``bgam.fitd``'s ``stepr``."""
_SP_STEP_CAP = 4.0
"""``Sl.fitChol``'s cap on the largest absolute ``log(sp)`` step."""
_DESCENT_TOL = 1.0e-7
"""``bgam.fitd``'s ``sum(grad * Nstep) > dev * 1e-7`` test."""
_DEV_FLOOR = 0.1
"""The ``0.1`` in ``abs(dev - devold) / (0.1 + abs(dev))``."""
_EPS = float(np.finfo(np.float64).eps)
_RANK_RTOL = _EPS**0.8
"""``Sl.setup``'s ``D > .Machine$double.eps^.8 * max(D)``: counts a penalty's rank where none is stated."""


@dataclass(frozen=True)
class PenaltyBlockStructure:
    """Which penalties share columns (``Sl.setup``'s blocks) and each penalty's support.

    ``groups[b]`` lists the indices (into the penalty list) of the penalties of block
    ``b``; ``supports[j]`` is the sorted column indices where penalty ``j`` is non-zero;
    ``ranks[b]`` is the block's rank (``Sl[[b]]$rank``)."""

    groups: tuple[tuple[int, ...], ...]
    supports: tuple[np.ndarray, ...]
    ranks: tuple[int, ...]


def penalty_block_structure(
    penalty_blocks: tuple[np.ndarray, ...], ranks: tuple[int | None, ...] | None = None
) -> PenaltyBlockStructure:
    """Group penalties that overlap in columns (union-find on their supports) and fix each group's rank.

    mgcv counterpart: ``Sl.setup`` (fast-REML.r, mgcv 1.9-4). A penalty that overlaps no other has the rank
    its smooth states (``ranks``, ``smooth$rank``). Where none is given, and for penalties that overlap, the
    rank is counted from the eigenvalues of the plain sum, as there."""
    n = len(penalty_blocks)
    supports: list[np.ndarray] = []
    for j, s in enumerate(penalty_blocks):
        cols = np.flatnonzero(np.any(s != 0.0, axis=0))
        if cols.size == 0:
            raise HgamValidationError(f"penalty_block_structure: penalty block {j} is zero.")
        supports.append(cols)
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    owner: dict[int, int] = {}
    for j, cols in enumerate(supports):
        for c in cols.tolist():
            if c in owner:
                parent[find(j)] = find(owner[c])
            else:
                owner[c] = j
    by_root: dict[int, list[int]] = {}
    for j in range(n):
        by_root.setdefault(find(j), []).append(j)
    groups = tuple(tuple(v) for v in sorted(by_root.values(), key=lambda v: v[0]))
    group_ranks: list[int] = []
    for g in groups:
        stated = None if ranks is None or len(g) > 1 else ranks[g[0]]
        if stated is not None:
            group_ranks.append(stated)
            continue
        cols = np.unique(np.concatenate([supports[j] for j in g]))
        ev = np.linalg.eigvalsh(np.sum([penalty_blocks[j][np.ix_(cols, cols)] for j in g], axis=0))
        group_ranks.append(int(np.sum(ev > ev.max() * _RANK_RTOL)))
    return PenaltyBlockStructure(groups=groups, supports=tuple(supports), ranks=tuple(group_ranks))


@dataclass(frozen=True)
class InitialRepara:
    """mgcv counterpart: the reparameterization of ``Sl.setup`` (fast-REML.r, ``cholesky = FALSE``, mgcv
    1.9-4), which ``Sl.initial.repara`` applies.

    In these coordinates the penalty of a smooth with one penalty is exactly the identity on the smooth's
    first ``rank`` coefficients and exactly zero on the rest. Penalties that overlap lie in the first ``rank``
    together, and are exactly zero on the rest. So what the penalties leave free (the straight line of a
    ``cr`` smooth) has coordinates of its own, and a very large smoothing parameter cannot drown it in
    rounding."""

    blocks: tuple[tuple[np.ndarray, np.ndarray], ...]
    """Per block, its columns and ``Sl[[b]]$D``: ``b.orig = D b.repara``, a vector where ``D`` is diagonal."""
    penalty_blocks: tuple[np.ndarray, ...]
    """The penalties in the new coordinates."""
    structure: PenaltyBlockStructure
    """:func:`penalty_block_structure` of :attr:`penalty_blocks`, with the ranks of the original ones."""
    roots: tuple[np.ndarray | None, ...]
    """``Sl[[b]]$rS``: per penalty a matrix ``r`` with ``r'r`` the penalty on its support, or ``None`` for the
    identity."""

    def root_s_beta(self, rho: np.ndarray, beta: np.ndarray) -> np.ndarray:
        """mgcv counterpart: ``Sl.rSb`` (fast-REML.r, mgcv 1.9-4): a vector linear in ``beta`` whose sum of
        squares is ``beta' S beta``, so that the penalty of a step cannot come out negative."""
        parts = []
        for lj, cols, root in zip(rho, self.structure.supports, self.roots, strict=True):
            parts.append(np.exp(lj / 2.0) * (beta[cols] if root is None else root @ beta[cols]))
        return np.concatenate(parts)

    def coef(self, beta: np.ndarray) -> np.ndarray:
        """``D beta``: a coefficient vector, or a matrix of them by column, in the original coordinates."""
        out = beta.copy()
        for cols, d in self.blocks:
            out[cols] = d @ beta[cols] if d.ndim == 2 else (d * beta[cols].T).T
        return out

    def score(self, f: np.ndarray) -> np.ndarray:
        """``D' f``: ``X'Wz``, or the rows of ``X'WX``, in the new coordinates."""
        out = f.copy()
        for cols, d in self.blocks:
            out[cols] = d.T @ f[cols] if d.ndim == 2 else (d * f[cols].T).T
        return out

    def hessian(self, xx: np.ndarray) -> np.ndarray:
        """``D' X'WX D``."""
        return self.score(self.score(xx).T).T

    def covariance(self, pp: np.ndarray) -> np.ndarray:
        """``D PP D'``."""
        return self.coef(self.coef(pp).T).T


def initial_repara(penalty_blocks: tuple[np.ndarray, ...], structure: PenaltyBlockStructure) -> InitialRepara:
    """:class:`InitialRepara` of the penalties. The ranks are ``structure``'s."""
    blocks: list[tuple[np.ndarray, np.ndarray]] = []
    new = [np.zeros_like(s) for s in penalty_blocks]
    supports: list[np.ndarray] = [np.zeros(0, dtype=np.intp)] * len(penalty_blocks)
    ranks: list[int] = []
    roots: list[np.ndarray | None] = [None] * len(penalty_blocks)
    for g, rank in zip(structure.groups, structure.ranks, strict=True):
        cols = np.unique(np.concatenate([structure.supports[j] for j in g]))
        sub = [penalty_blocks[j][np.ix_(cols, cols)] for j in g]
        total = np.sum(sub, axis=0)
        if len(g) == 1 and np.count_nonzero(total - np.diag(np.diag(total))) == 0:
            d = 1.0 / np.sqrt(np.diag(total))  # every column of a support is penalized, so none is zero
            penalized, rank = cols, cols.size
        else:
            values, vectors = eigh(total, driver="evr")  # R's eigen(symmetric = TRUE), then in its order
            values, d = values[::-1], vectors[:, ::-1]
            penalized = cols[:rank]
            if len(g) == 1:
                d = np.column_stack([d[:, :rank] / np.sqrt(values[:rank]), d[:, rank:]])
        blocks.append((cols, d))
        ranks.append(rank)
        for j, s in zip(g, sub, strict=True):
            supports[j] = penalized
            if len(g) == 1:
                new[j][penalized, penalized] = 1.0
            else:
                projected = d[:, :rank].T @ s @ d[:, :rank]
                projected = (projected + projected.T) / 2.0
                new[j][np.ix_(penalized, penalized)] = projected
                u, piv, r, _ = lapack.dpstrf(projected, tol=0.0, lower=0)  # mroot
                root = np.zeros((r, rank))
                root[:, piv - 1] = np.triu(u)[:r]
                roots[j] = root
    return InitialRepara(
        blocks=tuple(blocks),
        penalty_blocks=tuple(new),
        structure=PenaltyBlockStructure(
            groups=structure.groups, supports=tuple(supports), ranks=tuple(ranks)
        ),
        roots=tuple(roots),
    )


@dataclass(frozen=True)
class BamFitdIteration:
    """One performance-iteration step, as ``bam(maxit = k)`` would report it after step k."""

    iteration: int
    log_sp: np.ndarray
    """``log(sp)`` that ``Sl.fitChol`` was evaluated at in this iteration."""
    coef: np.ndarray
    penalised_deviance: float
    """``dev + bSb`` entering the convergence test (iteration 1: the deviance alone)."""
    n_halvings: int


@dataclass(frozen=True)
class BamFitdResult:
    """The converged (or ``maxit``) ``bgam.fitd`` fit."""

    coef: np.ndarray
    eta: np.ndarray
    mu: np.ndarray
    log_sp: np.ndarray
    n_iter: int
    converged: bool
    deviance: float
    edf: np.ndarray
    """``diag(PP %*% X'WX)``, per coefficient (``object$edf``)."""
    vp: np.ndarray
    """``PP * scale``."""
    xwx: np.ndarray
    """``X'WX`` at the last working weights, ``crossprod(object$R)`` (``summary.gam``'s tests)."""
    grad: np.ndarray = field(default_factory=lambda: np.zeros(0))
    """``object$outer.info$grad``: ``Sl.fitChol``'s REML gradient in ``log(sp)`` at the last
    smoothing-parameter update (the ``prop`` the loop ends with)."""
    hess: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    """``object$outer.info$hess``: that ``prop``'s REML Hessian (before the step's eigen-fix)."""
    db_drho: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))
    """``object$db.drho``: that ``prop``'s ``d(beta)/d(log sp)``, ``(p, M)``. ``Vc`` is built from it and
    :attr:`hess` (:func:`hgam.engine.gam_vcov.performance_iteration_covariance`)."""
    trace: tuple[BamFitdIteration, ...] = field(default_factory=tuple)
    scale: float = 1.0
    """``object$sig2``: 1 for a fixed-scale family, ``exp(log.phi)`` at the stop when it is estimated."""


def _additive(family: Family) -> bool:
    """``bgam.fitd``'s ``additive``: gaussian with the identity link."""
    return family.name == "gaussian" and family.link.name == "identity"


_FREE_SCALE_PORTED = (
    ("gaussian", "identity"),
    ("Gamma", "log"),
    ("Gamma", "inverse"),
    ("Gamma", "identity"),
    ("quasipoisson", "log"),
    ("quasibinomial", "logit"),
)
"""The free-scale (family, link) pairs whose ``scale <= 0`` branch of ``bgam.fitd`` is ported:
gaussian/identity (additive), Gamma/log, quasipoisson/log and quasibinomial/logit (not additive)."""


def _free_scale_ported(family: Family) -> bool:
    """Whether ``family`` is one of :data:`_FREE_SCALE_PORTED`."""
    return (family.name, family.link.name) in _FREE_SCALE_PORTED


def _initial_mu(family: Family, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    if family.name in ("poisson", "quasipoisson"):
        return np.asarray(y + 0.1, dtype=np.float64)  # poisson()/quasipoisson()$initialize
    if family.name in ("binomial", "quasibinomial"):  # quasibinomial()$initialize is binomial's
        return np.asarray((weights * y + 0.5) / (weights + 1.0), dtype=np.float64)
    if _additive(family):
        return y.copy()  # gaussian()$initialize: mustart <- y
    if family.name == "Gamma":
        # stats::Gamma()$initialize: stop on y <= 0, then mustart <- y
        if np.any(y <= 0.0):
            raise HgamValidationError(
                "bam_fitd: non-positive values not allowed for the 'Gamma' family "
                "(stats::Gamma()$initialize)."
            )
        return y.copy()
    raise HgamNotImplementedError(
        f"bam_fitd: family {family.name!r} is not in the supported subset (poisson, binomial, "
        "gaussian/identity, Gamma/log, quasipoisson/log, quasibinomial/logit); other quasi and extended "
        "families are "
        "different builds (ADR-260 amendment 2)."
    )


def _linkfun(family: Family, mu: np.ndarray) -> np.ndarray:
    name = family.link.name
    if name == "identity":
        return mu.copy()
    if name == "log":
        return np.asarray(np.log(mu), dtype=np.float64)
    if name == "logit":
        return np.asarray(np.log(mu / (1.0 - mu)), dtype=np.float64)
    if name == "cloglog":
        return np.asarray(np.log(-np.log1p(-mu)), dtype=np.float64)
    if name == "inverse":
        return np.asarray(1.0 / mu, dtype=np.float64)
    raise HgamNotImplementedError(f"bam_fitd: no linkfun for link {name!r}.")


def _weighted_cross_products(
    x: np.ndarray, w: np.ndarray, wz: np.ndarray, block_rows: int = 65_536
) -> tuple[np.ndarray, np.ndarray]:
    """``X'WX`` and ``X'(w z)`` accumulated over row blocks (no ``n x p`` temporary), for a model the compact
    design does not port. The blocks run on the fit's pool of threads (``nthreads``) and are added in their
    order, so the sums do not depend on how many there are."""
    n, p = x.shape
    xx = np.zeros((p, p), dtype=np.float64)
    xy = np.zeros(p, dtype=np.float64)

    def block(start: int) -> tuple[np.ndarray, np.ndarray]:
        xb = x[start : start + block_rows]
        return (xb * w[start : start + block_rows, None]).T @ xb, xb.T @ wz[start : start + block_rows]

    for xx_b, xy_b in ordered_map(block, range(0, n, block_rows), ahead=1):
        xx += xx_b
        xy += xy_b
    return xx, xy


@dataclass
class _FitChol:
    beta: np.ndarray
    grad: np.ndarray
    hess: np.ndarray
    step: np.ndarray
    pp: np.ndarray
    ldet_s: float
    ldet_xxs: float
    db: np.ndarray


def _r_cond(r: np.ndarray, c: int) -> float:
    """mgcv counterpart: ``R_cond`` (gdi.c, mgcv 1.9-4): the Cline, Moler, Stewart and Wilkinson (1979)
    estimate of the condition number of the leading ``c`` by ``c`` block of the upper triangular ``r``.
    Infinite where ``r`` has a zero on the diagonal, as in C."""
    p = np.zeros(c)
    y_inf = 0.0
    for k in range(c - 1, -1, -1):
        rkk = r[k, k]
        if rkk == 0.0:
            return np.inf
        yp = (1.0 - p[k]) / rkk
        ym = (-1.0 - p[k]) / rkk
        col = r[:k, k]
        pp = p[:k] + col * yp
        pm = p[:k] + col * ym
        if abs(yp) + float(np.sum(np.abs(pp))) >= abs(ym) + float(np.sum(np.abs(pm))):
            yk = yp
            p[:k] = pp
        else:
            yk = ym
            p[:k] = pm
        y_inf = max(y_inf, abs(yk))
    r_inf = float(np.max(np.sum(np.abs(np.triu(r[:c, :c])), axis=1))) if c > 0 else 0.0
    return r_inf * y_inf


def _r_rank(r: np.ndarray, tol: float = _EPS**0.9) -> int:
    """mgcv counterpart: ``Rrank`` (mgcv.r, mgcv 1.9-4): drop trailing columns of the pivoted triangle ``r``
    until ``R_cond``'s estimate times ``tol`` is below 1."""
    rank = min(r.shape)
    while rank > 0 and _r_cond(r, rank) * tol >= 1.0:
        rank -= 1
    return rank


def _pivoted_chol(a: np.ndarray) -> tuple[np.ndarray, np.ndarray, int]:
    """R's ``chol(a, pivot = TRUE)`` (LAPACK ``dpstrf`` with ``tol = -1``) as ``Sl.fitChol`` calls it: the
    upper triangle, the 0-based pivot, and the rank ``min(attr(R, "rank"), Rrank(R))``."""
    u, piv, rank, info = lapack.dpstrf(np.asarray(a, dtype=np.float64), tol=-1.0, lower=0)
    if info < 0:
        raise HgamComputationError(f"bam_fitd: dpstrf argument {-info} was illegal.")
    u = np.triu(u)
    return u, np.asarray(piv, dtype=np.int64) - 1, min(int(rank), _r_rank(u))


def _ldet_s_block(sub: list[np.ndarray], lam: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """mgcv counterpart: ``ldetSblock`` (fast-REML.r, mgcv 1.9-4): ``log|sum_j lam_j S_j|`` of penalties whose
    sum has full rank, and its derivatives in ``log(lam)``, from a pivoted Cholesky factor of that sum."""
    total = np.sum([lj * sj for lj, sj in zip(lam, sub, strict=True)], axis=0)
    d = np.diag(total).copy()
    d = np.sqrt(np.where(d > 0.0, d, 1.0))
    r, piv, rank, _ = lapack.dpstrf((total / d[:, None]) / d[None, :], tol=-1.0, lower=0)
    rr = np.triu(r)[:rank, :rank]
    piv = np.asarray(piv, dtype=np.intp)[:rank] - 1
    # R^-T (S_j / d d') R^-1 on the kept columns, symmetric
    rsr = []
    for sj in sub:
        half = solve_triangular(rr, sj[np.ix_(piv, piv)] / d[piv][:, None] / d[piv][None, :], trans="T")
        rsr.append(solve_triangular(rr, half.T, trans="T"))
    first = np.array([lj * float(np.trace(m)) for lj, m in zip(lam, rsr, strict=True)])
    second = np.diag(first) - np.outer(lam, lam) * np.array(
        [[float(np.sum(a * b)) for b in rsr] for a in rsr]
    )
    return 2.0 * float(np.sum(np.log(np.diag(rr)) + np.log(d[piv]))), first, second


def _fit_chol(
    xx: np.ndarray,
    f: np.ndarray,
    penalty_blocks: tuple[np.ndarray, ...],
    structure: PenaltyBlockStructure,
    rho: np.ndarray,
    tol: float,
    *,
    log_phi: float = 0.0,
    phi_fixed: bool = True,
    yy: float = 0.0,
    nobs: int = 0,
    mp: int = 0,
) -> _FitChol:
    """mgcv counterpart: ``Sl.fitChol`` (fast-REML.r), read from mgcv 1.9-1; the
    ``phi.fixed = FALSE`` branch read from mgcv 1.9-4 (unchanged between the two). ``xx``, ``f`` and the
    penalties are in :func:`initial_repara`'s coordinates, as in mgcv. Penalties that overlap need them.

    ``beta``, the gradient and exact Hessian of the fixed-weight working-model REML in
    ``rho = log(sp)``, and the capped Newton step. With ``phi_fixed=False`` the scale is a
    further coordinate ``log(phi)``: ``rss.bSb = yy - beta'f``, its gradient
    ``(-rss.bSb/phi + nobs - Mp)/2``, its cross derivatives ``-(rss1 + bSb1)/(2 phi)`` and
    its own second derivative ``rss.bSb/(2 phi)``; the step and its cap of 4 cover it too.
    ``db`` is ``Sl.iftChol``'s ``d1b``, ``d(beta)/d(rho_j) = -lambda_j PP S_j beta`` by column."""
    phi = float(np.exp(log_phi))
    lam = np.exp(rho)
    p = xx.shape[0]
    n_sp = len(penalty_blocks)
    s_lam = np.zeros((p, p), dtype=np.float64)
    for lj, s in zip(lam, penalty_blocks, strict=True):
        s_lam += lj * s
    a = xx + s_lam
    d = np.diag(a).copy()
    d = np.where(d > 0.0, np.sqrt(np.where(d > 0.0, d, 1.0)), 1.0)
    # Sl.fitChol: a pivoted Cholesky factor of the preconditioned penalised Hessian, with the columns past
    # its rank dropped (beta is 0 there and PP has zero rows and columns), so a nearly singular X'WX + S still
    # gives a fit, as in mgcv, rather than stopping.
    r_full, piv_full, r = _pivoted_chol((a / d[:, None]) / d[None, :])
    if r == 0:
        raise HgamComputationError("bam_fitd: X'WX + S_lambda has rank 0.")
    rr = r_full[:r, :r]
    piv = piv_full[:r]
    beta = np.zeros(p)
    beta[piv] = solve_triangular(rr, solve_triangular(rr, f[piv] / d[piv], trans="T"), lower=False) / d[piv]
    r_inv = solve_triangular(rr, np.eye(r), lower=False)
    pp = np.zeros((p, p))
    pp[np.ix_(piv, piv)] = r_inv @ r_inv.T  # chol2inv(R)
    pp = pp / d[:, None] / d[None, :]

    # ldetS(repara = FALSE), block by block
    ldet1 = np.zeros(n_sp)
    ldet2 = np.zeros((n_sp, n_sp))
    ldet_s = 0.0
    for g, rk in zip(structure.groups, structure.ranks, strict=True):
        if len(g) == 1:  # a multiple of the identity after Sl.initial.repara
            ldet_s += rk * float(rho[g[0]])
            ldet1[g[0]] = rk
            continue
        cols = np.unique(np.concatenate([structure.supports[j] for j in g]))
        sub = [penalty_blocks[j][np.ix_(cols, cols)] for j in g]
        value, first, second = _ldet_s_block(sub, lam[list(g)])
        ldet_s += value
        ldet1[list(g)] = first
        ldet2[np.ix_(g, g)] = second

    # log|X'WX + S| and (rss + bSb) derivatives, restricted to each penalty's support
    ps_cols: list[np.ndarray] = []  # P S_j restricted to the support columns, (p x m_j)
    u_vec: list[np.ndarray] = []  # S_j beta, padded to p
    s_sub: list[np.ndarray] = []
    for j, s in enumerate(penalty_blocks):
        cols = structure.supports[j]
        sj = s[np.ix_(cols, cols)]
        s_sub.append(sj)
        ps_cols.append(pp[:, cols] @ sj)
        uj = np.zeros(p, dtype=np.float64)
        uj[cols] = sj @ beta[cols]
        u_vec.append(uj)
    d1 = np.zeros(n_sp)
    d2 = np.zeros((n_sp, n_sp))
    r1 = np.zeros(n_sp)
    r2 = np.zeros((n_sp, n_sp))
    pu = [pp @ uj for uj in u_vec]
    for j in range(n_sp):
        cj = structure.supports[j]
        d1[j] = lam[j] * float(np.trace(ps_cols[j][cj, :]))
        bsb = float(beta @ u_vec[j])
        r1[j] = lam[j] * bsb
        for k in range(n_sp):
            ck = structure.supports[k]
            tr_jk = float(np.sum(ps_cols[j][ck, :] * ps_cols[k][cj, :].T))
            d2[j, k] = (d1[j] if j == k else 0.0) - lam[j] * lam[k] * tr_jk
            r2[j, k] = (r1[j] if j == k else 0.0) - 2.0 * lam[j] * lam[k] * float(u_vec[j] @ pu[k])
    grad = (d1 - ldet1 + r1 / phi) / 2.0
    hess = (d2 - ldet2 + r2 / phi) / 2.0
    if not phi_fixed:
        rss_bsb = yy - float(beta @ f)  # ||y - Xb||^2 + b'Sb = y'y - b'X'y at the minimiser
        grad = np.append(grad, (-rss_bsb / phi + nobs - mp) / 2.0)
        dvec = np.append(-r1, rss_bsb) / (2.0 * phi)
        hess = np.vstack([np.column_stack([hess, dvec[:n_sp]]), dvec])

    n_par = grad.size
    unconv = (np.abs(grad) > tol) | (np.abs(np.diag(hess)) > tol)
    step = np.zeros(n_par)
    if n_par > 0 and bool(unconv.any()):
        h = hess[np.ix_(unconv, unconv)]
        ev, vec = np.linalg.eigh(h)
        ev = np.abs(ev)
        floor = ev.max() * np.sqrt(_EPS)
        ev = np.where(ev < floor, floor, ev)
        step[unconv] = -vec @ ((vec.T @ grad[unconv]) / ev)
        ms = float(np.max(np.abs(step)))
        if ms > _SP_STEP_CAP:
            step = _SP_STEP_CAP * step / ms
    ldet_xxs = 2.0 * float(np.sum(np.log(np.diag(rr)) + np.log(d[piv])))
    db = np.column_stack([-lam[j] * pu[j] for j in range(n_sp)])
    return _FitChol(
        beta=beta,
        grad=grad,
        hess=hess,
        step=step,
        pp=pp,
        ldet_s=ldet_s,
        ldet_xxs=ldet_xxs,
        db=db,
    )


def bam_fitd(
    x: np.ndarray | None,
    penalty_blocks: tuple[np.ndarray, ...],
    y: np.ndarray,
    family: Family,
    *,
    offset: np.ndarray | None = None,
    prior_weights: np.ndarray | None = None,
    maxit: int = MAXIT,
    epsilon: float = EPSILON,
    structure: PenaltyBlockStructure | None = None,
    compact: CompactDesign | None = None,
    scale: float | None = None,
) -> BamFitdResult:
    """mgcv counterpart: ``bgam.fitd`` (bam.r), read from mgcv 1.9-1; the ``scale <= 0`` branch
    (additive and not) and the ``scale > 0`` branch for a quasi family read from mgcv 1.9-4.

    Run ``mgcv:::bgam.fitd``'s performance iteration on the supplied design.

    Args:
        x: ``(n, p)`` design (intercept and parametric columns included), or ``None`` when ``compact`` is
            given: the fit then reads the design only through ``compact``, as ``bgam.fitd`` reads ``G$Xd``.
        penalty_blocks: one ``(p, p)`` matrix per smoothing parameter, zero outside its
            term's columns (:class:`~hgam.engine.gam_model.ModelDesign` layout).
        y: response (counts for Poisson; proportion for binomial with ``prior_weights``
            the trial counts).
        family: Poisson or binomial (fixed scale), or gaussian/identity, Gamma/log or
            quasipoisson/log or quasibinomial/logit (scale estimated).
        offset: linear-predictor offset (default zero).
        prior_weights: prior weights (default one).
        maxit, epsilon: ``gam.control()`` defaults; exposed only so the iteration trace
            can be compared with ``bam(control = gam.control(maxit = k))``.
        structure: precomputed :func:`penalty_block_structure` (computed if omitted).
        compact: the same design in ``bam(discrete = TRUE)``'s compact form. When given, ``X'WX`` and
            ``X'Wz`` are formed from it by hgam's chunked dense products
            (:meth:`~hgam.frontend.discrete_design.CompactDesign.cross_products`), hgam's substitution for
            ``XWXd`` / ``XWyd``. ``X beta`` is ``x @ beta`` when ``x`` is given and ``Xbd`` on ``compact``
            (:meth:`~hgam.frontend.discrete_design.CompactDesign.xb`) when it is not, as in ``bgam.fitd``.
        scale: ``bam``'s ``scale > 0``: a fixed scale for quasipoisson/log (``fix.family.var`` gives a quasi
            family ``family$scale = -1``, so ``bgam.fitd`` keeps the caller's value). ``log.phi <-
            log(scale)`` (``if (scale>0) log.phi <- log(scale)``), ``Sl.fitChol(..., phi.fixed = TRUE)``,
            no ``log(phi)`` coordinate, and ``Vp = PP * scale``. ``None`` (``scale <= 0``) estimates it for a
            free-scale family. Refused for other families.

    Raises:
        HgamValidationError: an unsupported family/link or malformed input.
        HgamComputationError: ``X'WX + S`` not positive definite, non-finite deviance
            or coefficients (``bgam.fitd`` stops in the same places).
    """
    y = np.asarray(y, dtype=np.float64)
    if x is None:
        if compact is None:
            raise HgamValidationError("bam_fitd: give the design x, its compact form, or both.")
        n, p = int(compact.k.shape[0]), compact.width
    else:
        x = np.asarray(x, dtype=np.float64)
        n, p = x.shape
    if compact is not None and (compact.k.shape[0] != n or compact.width != p):
        raise HgamValidationError(
            f"bam_fitd: the compact design has {compact.k.shape[0]} rows and {compact.width} coefficients; "
            f"x is {n} by {p}."
        )
    off = np.zeros(n) if offset is None else np.asarray(offset, dtype=np.float64)
    wt = np.ones(n) if prior_weights is None else np.asarray(prior_weights, dtype=np.float64)
    additive = _additive(family)
    if not family.dispersion_fixed and not _free_scale_ported(family):
        raise HgamNotImplementedError(
            f"bam_fitd: family {family.name!r} (link {family.link.name!r}) estimates its scale; the "
            "scale <= 0 branch is ported only for gaussian/identity, Gamma/log, quasipoisson/log and "
            "quasibinomial/logit "
            "(ADR-260 amendment 2)."
        )
    if scale is not None:
        if (family.name, family.link.name) != ("quasipoisson", "log"):
            raise HgamNotImplementedError(
                f"bam_fitd: scale= (a fixed scale) for family {family.name!r} (link {family.link.name!r}) is "
                "not ported; bgam.fitd's scale > 0 branch is ported for quasipoisson/log only."
            )
        if not (np.isfinite(scale) and scale > 0.0):
            raise HgamValidationError(f"bam_fitd: a fixed scale must be finite and positive, got {scale!r}.")
    if len(penalty_blocks) == 0:
        raise HgamValidationError("bam_fitd: no penalty blocks — nothing for bam to select.")
    st = structure if structure is not None else penalty_block_structure(penalty_blocks)
    rep = initial_repara(penalty_blocks, st)
    n_sp = len(penalty_blocks)
    free_scale = not family.dispersion_fixed and scale is None
    n_par = n_sp + 1 if free_scale else n_sp  # bgam.fitd's lsp0[n.sp + 1] holds log(phi)
    mp = p - int(sum(rep.structure.ranks))  # Mp <- ncol(G$X) - rank, over Sl's blocks

    mu = family.link.linkinv(_linkfun(family, _initial_mu(family, y, wt)))
    eta = _linkfun(family, _initial_mu(family, y, wt))
    dev = family.deviance(y, mu, wt)
    coef = np.zeros(p)
    coef0 = eta0 = b0 = None
    nstep = np.zeros(n_par)
    lsp0 = np.zeros(n_par)
    lsp = np.zeros(n_par)
    log_phi = 0.0 if scale is None else float(np.log(scale))  # if (scale>0) log.phi <- log(scale)
    pen_dev = dev  # `reml <- dev` at iteration 1 is the tolerance scale
    reml = dev
    trace: list[BamFitdIteration] = []
    prop: _FitChol | None = None
    converged = False
    xx = np.zeros((p, p))
    f = np.zeros(p)
    y_norm2 = 0.0
    n_iter = 0

    def x_beta(beta: np.ndarray) -> np.ndarray:
        if x is not None:
            return np.asarray(x @ beta, dtype=np.float64)
        assert compact is not None
        return compact.xb(beta)

    for it in range(1, maxit + 1):
        n_iter = it
        devold = pen_dev
        n_halv = 0
        if it == 1 or not additive:
            if it > 1:
                del mu  # not read again, so not held beside the new eta and mu (finding 0003)
                eta = x_beta(coef) + off
                beta_cur = prop.beta  # in rep's coordinates, as b0 is
                rsb = rep.root_s_beta(lsp[:n_sp], beta_cur)
                if it > 2:
                    rsb0 = rep.root_s_beta(lsp[:n_sp], b0)
                    bsb0 = float(rsb0 @ rsb0)
                    dev0 = dev  # bgam.fitd's sum(dev.resids(y, mu0, w)), at the last iteration's mu
            kk = 1
            while True:
                mu = family.link.linkinv(eta)
                dev = family.deviance(y, mu, wt)
                if it > 2:
                    bsb = float(rsb @ rsb)
                    if ((not np.isfinite(dev)) or dev0 + bsb0 < dev + bsb) and kk < _HALVING_CAP:
                        istepr = 1.0 - 1.0 / _STEPR
                        coef = coef0 * istepr + coef / _STEPR
                        eta = eta0 * istepr + eta / _STEPR
                        beta_cur = b0 * istepr + beta_cur / _STEPR
                        rsb = rsb0 * istepr + rsb / _STEPR
                        kk += 1
                        n_halv += 1
                        continue
                break
            if it > 1:
                # eta is rebound, never written in place, so the step-control copy is a reference, as R's
                # `eta0 <- eta` is. bgam.fitd also keeps mu0, only to recompute the deviance it has just had.
                coef0, eta0, b0 = coef.copy(), eta, beta_cur
                pen_dev = dev + float(rsb @ rsb)
            else:
                pen_dev = dev
                reml = dev
            # bgam.fitd's z and w, R's operations in R's order, written in place so that at most three
            # n-vectors beyond eta, mu and their step-control copies are live (the fit's memory at 10^7,
            # finding 0003). The values are those of the expression form bit for bit.
            mu_eta = np.asarray(family.link.mu_eta(eta), dtype=np.float64)
            good = mu_eta != 0.0
            if not good.all():
                mu_eta = np.where(good, mu_eta, 0.1)
            del good
            z = eta - off
            w = y - mu
            w /= mu_eta
            z += w  # z = (eta - off) + (y - mu) / mu_eta
            np.square(mu_eta, out=w)
            del mu_eta
            np.multiply(wt, w, out=w)
            w /= family.variance(mu)  # w = (wt * mu_eta^2) / V(mu)
            wz = np.square(z)
            np.multiply(w, wz, out=wz)
            y_norm2 = float(np.sum(wz))  # sum(w * z^2)
            np.multiply(w, z, out=wz)
            del z
            if x is not None and compact is None:
                xx, f = _weighted_cross_products(x, w, wz)
            else:
                assert compact is not None
                w = compact.row_sums(w)
                wz = compact.row_sums(wz)
                xx, f = compact.cross_products(w, wz, summed=True)
            del w, wz
            xx_rep, f_rep = rep.hessian(xx), rep.score(f)
        else:
            # additive: X'WX and X'Wz are fixed after iteration 1; `dev <- qrx$y.norm2 - sum(coef*qrx$f)`
            # is the penalised deviance at the current coefficients (no step control on beta).
            pen_dev = y_norm2 - float(coef @ f)
        if not np.isfinite(pen_dev):
            raise HgamComputationError("bam_fitd: non-finite deviance.")
        if (
            it > 2
            and abs(pen_dev - devold) / (_DEV_FLOOR + abs(pen_dev)) < epsilon
            and (not free_scale or abs(float(nstep[n_sp])) < epsilon * (abs(log_phi) + 1.0))
        ):
            converged = True
            break
        if it == 1:
            lsp0 = np.log(10.0) * initial_log10_lambda_from_xx_diag(np.diag(xx).copy(), penalty_blocks)
            if free_scale:
                # coef is NULL, so lsp0[n.sp+1] <- log(var(as.numeric(G$y)) * .05)
                lsp0 = np.append(lsp0, np.log(float(np.var(y, ddof=1)) * 0.05))
        while True:
            lsp = lsp0 + nstep
            if free_scale:
                log_phi = float(lsp[n_sp])
            prop = _fit_chol(
                xx_rep,
                f_rep,
                rep.penalty_blocks,
                rep.structure,
                lsp[:n_sp],
                tol=abs(reml) * np.sqrt(_EPS),
                log_phi=log_phi,
                phi_fixed=not free_scale,
                yy=y_norm2,
                nobs=n,
                mp=mp,
            )
            if float(np.max(nstep)) == 0.0:
                nstep, lsp0 = prop.step, lsp
                break
            if float(np.sum(prop.grad * nstep)) > pen_dev * _DESCENT_TOL:
                nstep = nstep / 2.0
            else:
                nstep, lsp0 = prop.step, lsp
                break
        coef = rep.coef(prop.beta)
        if not np.all(np.isfinite(coef)):
            raise HgamComputationError(f"bam_fitd: non-finite coefficients at iteration {it}.")
        reml = (pen_dev / np.exp(log_phi) - prop.ldet_s + prop.ldet_xxs) / 2.0
        trace.append(
            BamFitdIteration(
                iteration=it,
                log_sp=lsp[:n_sp].copy(),
                coef=coef.copy(),
                penalised_deviance=float(pen_dev),
                n_halvings=n_halv,
            )
        )
    if prop is None:
        raise HgamComputationError("bam_fitd: converged before any smoothing step.")
    eta_out = x_beta(coef) + off
    pp = rep.covariance(prop.pp)
    f_mat = pp @ xx
    scale = float(np.exp(log_phi))
    return BamFitdResult(
        coef=coef,
        eta=eta_out,
        mu=family.link.linkinv(eta_out),
        log_sp=lsp[:n_sp].copy(),
        n_iter=n_iter,
        converged=converged,
        deviance=float(family.deviance(y, family.link.linkinv(eta_out), wt)) if additive else float(dev),
        edf=np.diag(f_mat).copy(),
        vp=pp * scale,
        xwx=xx.copy(),
        grad=prop.grad.copy(),
        hess=prop.hess.copy(),
        db_drho=rep.coef(prop.db),
        trace=tuple(trace),
        scale=scale,
    )
