"""``summary.gam``'s smooth-term test for fully penalised terms: ``reTest`` and ``recov`` (mgcv.r).

A smooth with ``null.space.dim == 0`` (every term of a ``select=TRUE`` fit) is tested by ``reTest``
(Wood 2013, *Biometrika* 100, 221-228, section 3): the statistic is ``||Rm b_m||^2 / sig2``, where
``Rm`` is the ``m`` block of the QR factor of ``[R; sqrt(S_lambda)']`` with term ``m``'s columns moved
last (``recov``), and the reference distribution is a weighted sum of chi-squared(1) variables whose
weights are the eigenvalues of ``crossprod(Rm B) / sig2`` with ``B B' = Ve[m, m]``. ``Ref.df`` is the
number of those eigenvalues above ``max * eps^0.8``.

Ported here: the statistic (``Chi.sq``), ``Ref.df`` and the p-value (``psum.chisq(stat, ev)``, Davies'
algorithm in ``hgam.frontend.davies``, with the ``liu2`` fallback), with or without random-effect terms
beside ``m`` (``recov``'s ``re`` branch: those terms are treated as random in ``Ve`` and ``Rm``). Terms with
a null space (``testStat``) and the estimated-scale p-value are not ported.
"""

import warnings

import numpy as np
from scipy.linalg import lapack
from scipy.stats import chi2, ncx2

from hgam.errors import HgamComputationError, HgamValidationError
from hgam.frontend.davies import davies

__all__ = ["liu2", "mroot", "psum_chisq", "re_test", "recov"]

_EPS = float(np.finfo(np.float64).eps)


def mroot(a: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``mroot`` (mgcv.r), ``method = "chol"``, mgcv 1.9-1 (unchanged in 1.9-4).

    ``B`` with ``B B' = A`` for a symmetric non-negative definite ``A``, ``rank(A)`` columns.
    ``chol(A, pivot = TRUE, tol = 0)`` is LAPACK's ``dpstrf`` with ``TOL = 0``, called here
    through SciPy: the pivoted Cholesky stops at the first non-positive pivot, which sets the
    rank. As in mgcv the trailing block is zeroed, the columns are put back in their original
    order and the first ``rank`` rows are transposed."""
    a = np.asarray(a, dtype=np.float64)
    if a.ndim != 2 or a.shape[0] != a.shape[1]:
        raise HgamValidationError(f"mroot: a square matrix is required, got shape {a.shape}.")
    # all.equal(A, t(A)): mean relative difference against tolerance 1.5e-8 (PR #23 review nit).
    if np.sum(np.abs(a - a.T)) > 1.5e-8 * np.sum(np.abs(a)):
        raise HgamValidationError("mroot: supplied matrix not symmetric.")
    p = a.shape[0]
    u, piv, rank, info = lapack.dpstrf(a, tol=0.0, lower=0)
    if info < 0:
        raise HgamComputationError(f"mroot: dpstrf argument {-info} was illegal.")
    u = np.triu(u)
    if rank < p:
        u[rank:, rank:] = 0.0
    order = np.argsort(piv - 1)
    return np.ascontiguousarray(u[:, order][:rank, :].T)


def bam_r(xwx: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``object$R`` in ``bgam.fitd`` (bam.r), mgcv 1.9-4, one thread:
    ``R <- suppressWarnings(chol(qrx$R, pivot = TRUE)); R[, attr(R, "pivot")] <- R``.

    ``chol(pivot = TRUE)`` is LAPACK's ``dpstrf`` with R's default ``tol = -1`` (here through SciPy), and
    R zeroes only the strict lower triangle (``La_chol``). When ``X'WX`` is rank deficient (``rank < p``),
    ``dpstrf`` stops at the rank and leaves rows ``rank + 1 .. p`` of its trailing block as they were at
    that step, not factored; mgcv keeps them. So ``R'R`` is not ``X'WX`` then, and ``recov``, which
    reads ``b$R``, depends on that block; it is kept here too (``mroot`` zeroes it, this does not). Which
    columns land in it follows ``dpstrf``'s choice among tied pivots, so where ``X'WX`` has more than one
    deficient direction the block, and what ``recov``'s ``re`` branch gives, can move with rounding
    (``make_fixtures.R`` section 72b). For a full-rank ``X'WX``, ``R'R = X'WX``. ``bam(nthreads > 1)``
    uses mgcv's ``pchol`` instead, which is not ported."""
    a = np.asarray(xwx, dtype=np.float64)
    u, piv, _, info = lapack.dpstrf(a, tol=-1.0, lower=0)
    if info < 0:
        raise HgamComputationError(f"bam_r: dpstrf argument {-info} was illegal.")
    u = np.triu(u)
    out = np.empty_like(u)
    out[:, piv - 1] = u
    return out


def _recov_rm(r: np.ndarray, s_total: np.ndarray, block: slice) -> np.ndarray:
    """mgcv counterpart: ``recov(b, re = NULL, m)`` (mgcv.r), mgcv 1.9-1: the ``m > 0`` branch
    with no random terms. ``Rm`` is the trailing block of the unpivoted QR of ``[R; mroot(S)']``
    with term ``m``'s columns moved last. NumPy's Householder QR replaces LINPACK's ``dqrdc2``
    (``tol = 0``: no pivoting); the rows of ``Rm`` may differ in sign, which no use of it sees."""
    lrb = np.vstack([r, mroot(s_total).T])
    cols = np.arange(lrb.shape[1])
    inside = cols[block]
    outside = np.setdiff1d(cols, inside)
    lrb = lrb[:, np.concatenate([outside, inside])]
    rr = np.linalg.qr(lrb, mode="r")
    if rr.shape[0] < rr.shape[1]:
        raise HgamComputationError("recov: [R; mroot(S)'] has fewer rows than columns.")
    k = inside.size
    return rr[-k:, -k:]


def _pseudo_root(s2: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``recov``'s "pseudoinvert S2" step (mgcv.r), mgcv 1.9-4: ``M`` with
    ``M'M = S2^-``, eigenvalues below ``max * eps^0.8`` treated as zero. The three branches are
    mgcv's: a 1 x 1 ``S2``, a diagonal ``S2`` (every ``re`` penalty), and an eigen-decomposition."""
    if s2.shape[0] == 1:
        return np.array([[1.0 / np.sqrt(s2[0, 0])]])
    ds2 = np.diag(s2).copy()
    if np.max(np.abs(np.diag(ds2) - s2)) == 0.0:
        keep = ds2 > np.max(ds2) * _EPS**0.8
        ds2[keep] = 1.0 / ds2[keep]
        ds2[~keep] = 0.0
        return np.diag(np.sqrt(ds2))
    values, vectors = np.linalg.eigh((s2 + s2.T) / 2.0)
    keep = values > np.max(values) * _EPS**0.8
    values[keep] = 1.0 / values[keep]
    values[~keep] = 0.0
    return np.sqrt(values)[:, None] * vectors.T


def recov(
    xwx: np.ndarray,
    s_total: np.ndarray,
    vp: np.ndarray,
    random: tuple[slice, ...],
    block: slice,
    sig2: float,
) -> tuple[np.ndarray, np.ndarray]:
    """mgcv counterpart: ``recov(b, re, m)`` (mgcv.r), mgcv 1.9-4, the branch with ``length(re) > 0``
    and ``m > 0``: returns ``(Ve, Rm)``, the frequentist covariance with the terms in ``random``
    treated as random effects, and the unpenalised root of term ``m`` with those terms dropped.

    ``b$R`` is :func:`bam_r` of ``X'WX``, bam's own factor. ``Ve`` and ``Rm'Rm`` depend on ``R`` only
    through ``R'R`` (``Ve = Vp (R'R + R'R2 S2^- R2'R) Vp / sig2``). Where ``X'WX`` is full rank that is
    ``X'WX`` and any factor gives mgcv's values. Where it is rank deficient, ``R'R != X'WX``: the result
    depends on ``bam_r``'s unfactored trailing block, which follows ``dpstrf``'s tie-breaking and the LAPACK
    build (``make_fixtures.R`` section 72b). ``S1`` and ``S2`` are the fixed and random blocks of
    ``sum_j sp_j S_j``: penalties never span two terms, so this equals mgcv's assembly term by term.
    ``chol`` is NumPy's (upper factor as ``L``), and LINPACK's unpivoted QR is NumPy's Householder QR;
    ``Rm``'s rows may differ in sign, which no use of it sees.

    Args:
        xwx: ``X'WX`` at the fit's final working weights.
        s_total: ``sum_j sp_j S_j`` over every smooth, full size.
        vp: the Bayesian covariance ``Vp``.
        random: each random-effect term's coefficients (``re``), none of them overlapping ``block``.
        block: term ``m``'s coefficients (``first.para:last.para``).
        sig2: ``b$sig2``.
    """
    p = xwx.shape[0]
    cols = np.arange(p)
    rind = np.zeros(p, dtype=bool)
    for r_block in random:
        rind[r_block] = True
    if np.any(rind[block]):
        raise HgamValidationError("recov: m can't be in re")
    r = bam_r(xwx)
    r1 = r[:, ~rind]
    r2 = r[:, rind]
    s1 = s_total[np.ix_(~rind, ~rind)]
    s2 = s_total[np.ix_(rind, rind)]
    m_root = _pseudo_root(s2)
    mr2 = m_root @ r2.T
    l_upper = np.linalg.cholesky(np.eye(r.shape[0]) + mr2.T @ mr2).T
    lrb = np.vstack([l_upper @ r1, mroot(s1).T])
    fixed = cols[~rind]
    inside = np.flatnonzero(np.isin(fixed, cols[block]))
    outside = np.setdiff1d(np.arange(fixed.size), inside)
    rr = np.linalg.qr(lrb[:, np.concatenate([outside, inside])], mode="r")
    if rr.shape[0] < rr.shape[1]:
        raise HgamComputationError("recov: [L R1; mroot(S1)'] has fewer rows than columns.")
    k = inside.size
    lrv = l_upper @ r @ vp
    return lrv.T @ lrv / sig2, rr[-k:, -k:]


def re_test(
    coef: np.ndarray,
    xwx: np.ndarray,
    s_total: np.ndarray,
    vp: np.ndarray,
    block: slice,
    sig2: float = 1.0,
    scale_estimated: bool = False,
    random: tuple[slice, ...] = (),
) -> tuple[float, int, float]:
    """mgcv counterpart: ``reTest(b, m)`` (mgcv.r), mgcv 1.9-4 (unchanged from 1.9-1): returns
    ``(stat, rank, pval)``, ``summary.gam``'s ``Chi.sq``, ``Ref.df`` and p-value. For a fixed scale
    ``pval = psum.chisq(stat, ev)``; the estimated-scale branch (``psum.chisq(0, c(ev, -stat/k), ...)``)
    is not ported and is refused (``scale_estimated``).

    Args:
        coef: all coefficients (``coef(b)``).
        xwx: ``X'WX`` at the fit's final working weights; ``b$R`` is :func:`bam_r` of it, as bam
            builds it (with the unfactored trailing block where ``X'WX`` is rank deficient).
        s_total: ``sum_j sp_j S_j`` over every smooth, full size.
        vp: the Bayesian covariance ``Vp = PP * sig2``; ``Ve = F Vp = Vp X'WX Vp / sig2`` (``bam``'s
            ``object$Ve <- F %*% object$Vp`` with ``F = PP X'WX``, bam.r).
        block: term ``m``'s coefficients (``first.para:last.para``).
        sig2: ``b$sig2``: 1 for poisson and binomial, the caller's value for a fixed quasi scale.
        scale_estimated: ``b$scale.estimated``; ``True`` is refused (that p-value is not ported).
        random: the coefficients of every other smooth with ``$random`` set (``bs="re"``), ``reTest``'s
            ``rind``. Empty: ``recov``'s ``length(re) < 1`` branch (``Ve = (Ve + t(Ve)) / 2``); otherwise
            :func:`recov`'s ``re`` branch.
    """
    if scale_estimated:
        raise NotImplementedError(
            "re_test: the estimated-scale p-value (psum.chisq with -stat/k) is not ported."
        )
    if not (np.isfinite(sig2) and sig2 > 0.0):
        raise HgamValidationError(f"re_test: sig2 must be finite and positive, got {sig2!r}.")
    if random:
        ve, rm = recov(xwx, s_total, vp, random, block, sig2)
    else:
        rm = _recov_rm(bam_r(xwx), s_total, block)
        ve = vp @ xwx @ vp / sig2
        ve = (ve + ve.T) / 2.0
    b_mat = mroot(ve[block, block])
    d = rm @ coef[block]
    stat = float(d @ d) / sig2
    rb = rm @ b_mat
    ev = np.linalg.eigvalsh(rb.T @ rb / sig2)
    ev[ev < 0.0] = 0.0
    rank = int(np.sum(ev > np.max(ev) * _EPS**0.8)) if ev.size else 0
    pval = float(psum_chisq(stat, ev)[0])
    return stat, rank, pval


def psum_chisq(
    q: float | np.ndarray,
    lb: np.ndarray,
    df: np.ndarray | int | None = None,
    nc: np.ndarray | float | None = None,
    sigz: float = 0.0,
    lower_tail: bool = False,
    tol: float = 2e-5,
    nlim: int = 100000,
) -> np.ndarray:
    """mgcv counterpart: ``psum.chisq`` (mgcv.r), mgcv 1.9-4 (unchanged from 1.9-1).

    ``Pr(q > sum_j lb[j] X_j + sigz Z)`` (``lower_tail=True``) or its complement (the default), with
    ``X_j`` chi-squared on ``df[j]`` degrees of freedom and non-centrality ``nc[j]``, ``Z`` standard
    normal, by Davies' algorithm (``davies``). On ``ifault`` 2 mgcv warns and keeps Davies' value; on any
    other fault it warns and falls back to ``liu2`` when every ``nc`` is 0 (else ``NaN``, R's ``NA``).
    As in mgcv, the fallback is ``liu2``'s upper tail whatever ``lower_tail`` is."""
    qv = np.atleast_1d(np.asarray(q, dtype=np.float64))
    lbv = np.atleast_1d(np.asarray(lb, dtype=np.float64))
    r = lbv.size
    dfv = np.ones(r) if df is None else np.atleast_1d(np.asarray(df, dtype=np.float64))
    ncv = np.zeros(r) if nc is None else np.atleast_1d(np.asarray(nc, dtype=np.float64))
    if dfv.size == 1:
        dfv = np.repeat(dfv, r)
    if ncv.size == 1:
        ncv = np.repeat(ncv, r)
    if dfv.size != r or ncv.size != r:
        raise HgamValidationError("psum_chisq: lengths of lb, df and nc must match.")
    dfv = np.round(dfv)  # R's round: half to even, as np.round
    if np.any(dfv < 1):
        raise HgamValidationError("psum_chisq: df must be positive integers.")
    if np.all(lbv == 0):
        raise HgamValidationError("psum_chisq: at least one element of lb must be non-zero.")
    if sigz < 0:
        sigz = 0.0
    dfi = dfv.astype(np.int64)
    p = qv.copy()
    for i, qi in enumerate(qv):
        res = davies(lbv, ncv, dfi, sigz, float(qi), nlim, tol)
        if res.ifault != 0:
            if res.ifault == 2:
                warnings.warn("psum_chisq: danger of round-off error", RuntimeWarning, stacklevel=2)
                p[i] = res.c if lower_tail else 1 - res.c
            else:
                warnings.warn(
                    "psum_chisq: failure of Davies method, falling back on Liu et al approximation",
                    RuntimeWarning,
                    stacklevel=2,
                )
                p[i] = liu2(np.array([qi]), lbv, h=dfv)[0] if np.all(ncv == 0) else np.nan
        else:
            p[i] = res.c if lower_tail else 1 - res.c
    return p


def liu2(
    x: float | np.ndarray, lam: np.ndarray, h: np.ndarray | None = None, lower_tail: bool = False
) -> np.ndarray:
    """mgcv counterpart: ``liu2`` (mgcv.r), mgcv 1.9-4: Liu, Tang and Zhang's (2009) approximation to
    ``Pr[sum_i lam_i chisq_{h_i} > x]`` (``lower_tail=False``). ``pchisq(..., ncp = delta)`` is SciPy's
    ``ncx2`` (``chi2`` where ``delta`` is 0), in place of R's ``pnchisq``."""
    xv = np.atleast_1d(np.asarray(x, dtype=np.float64))
    lamv = np.atleast_1d(np.asarray(lam, dtype=np.float64))
    hv = np.ones(lamv.size) if h is None else np.atleast_1d(np.asarray(h, dtype=np.float64))
    if hv.size != lamv.size:
        raise HgamValidationError("liu2: lambda and h should have the same length!")
    lh = lamv * hv
    mu_q = np.sum(lh)
    lh = lh * lamv
    c2 = np.sum(lh)
    lh = lh * lamv
    c3 = np.sum(lh)
    xpos = xv > 0
    res = 1 + 0 * xv
    if np.sum(xpos) == 0 or c2 <= 0:
        return res
    s1 = c3 / c2**1.5
    s2 = np.sum(lh * lamv) / c2**2
    sig_q = np.sqrt(2 * c2)
    t = (xv[xpos] - mu_q) / sig_q
    if s1**2 > s2:
        a = 1 / (s1 - np.sqrt(s1**2 - s2))
        delta = s1 * a**3 - a**2
        l_ = a**2 - 2 * delta
    else:
        a = 1 / s1
        delta = 0.0
        if c3 == 0:
            return res
        l_ = c2**3 / c3**2
    mu_x = l_ + delta
    sig_x = np.sqrt(2) * a
    z = t * sig_x + mu_x
    if delta == 0:
        res[xpos] = chi2.cdf(z, l_) if lower_tail else chi2.sf(z, l_)
    else:
        res[xpos] = ncx2.cdf(z, l_, delta) if lower_tail else ncx2.sf(z, l_, delta)
    return res
