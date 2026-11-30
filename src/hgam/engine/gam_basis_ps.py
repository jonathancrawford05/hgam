"""The P-spline basis, ``s(x, bs="ps")`` (Eilers and Marx): cubic B-splines on evenly spaced knots with a
second-order difference penalty.

mgcv counterpart: ``smooth.construct.ps.smooth.spec`` and ``Predict.matrix.pspline.smooth`` (smooth.r), mgcv
1.9-4, at mgcv's default ``m = c(2, 2)`` (``m[1] = 2``: cubic, spline order ``m[1] + 2 = 4``; ``m[2] = 2``:
second differences) with knots placed or supplied, no ``mono`` and ``deriv = 0``. ``smoothCon`` then applies
``scale.penalty`` and the ``colMeans(X)`` sum-to-zero constraint, exactly as for cr
(:func:`hgam.engine.gam_basis_cr.absorb_sum_to_zero_constraint`).

R's ``splines::spline.des`` (de Boor's recursion in ``splines.c``) is replaced by
``scipy.interpolate.BSpline`` evaluated with identity coefficients: the same B-spline basis on the same knots,
so the design agrees to rounding. There is no eigen step, so unlike ``cs`` and ``ts`` the basis has no gauge.
"""

import warnings

import numpy as np
from scipy.interpolate import BSpline

from hgam.engine.gam_basis_cr import _r_norm_inf, _r_norm_one
from hgam.errors import HgamComputationError, HgamNotImplementedError, HgamValidationError

__all__ = [
    "PS_DEGREE",
    "PS_DIFFERENCE_ORDER",
    "ps_basis",
    "ps_default_knots",
    "ps_design",
    "ps_knots",
    "ps_penalty",
    "ps_predict_design",
]

PS_DEGREE = 2
"""``m[1]`` at mgcv's default: the B-spline is of order ``m[1] + 2 = 4`` (cubic, degree 3)."""
PS_DIFFERENCE_ORDER = 2
"""``m[2]`` at mgcv's default: the penalty is on second differences of the coefficients."""
_SPLINE_DEGREE = PS_DEGREE + 1
"""The polynomial degree of the B-splines, ``m[1] + 1`` (``spline.des``'s ``ord`` is ``m[1] + 2``)."""


def ps_default_knots(x: np.ndarray, k: int) -> np.ndarray:
    """mgcv counterpart: the knot block of ``smooth.construct.ps.smooth.spec`` (smooth.r), mgcv 1.9-4, with no
    supplied knots.

    ``nk <- bs.dim - m[1]`` interior knots; the data range is widened by 0.1% each side
    (``xl - xr * 0.001``, ``xu + xr * 0.001``), ``dx <- (xu - xl) / (nk - 1)``, and the knots are
    ``seq(xl - dx * (m[1] + 1), xu + dx * (m[1] + 1), length = nk + 2 * m[1] + 2)``.
    """
    x = np.asarray(x, dtype=np.float64)
    nk = k - PS_DEGREE
    if nk <= 1:
        # mgcv stops at nk <= 0; nk = 1 divides by zero in dx.
        raise HgamValidationError(f"ps_default_knots: k={k} is too small for a cubic P-spline (k >= 4).")
    xl, xu = float(np.min(x)), float(np.max(x))
    xr = xu - xl
    if not xr > 0.0:
        raise HgamValidationError(
            "ps_default_knots: the covariate is constant, so it has no range to place knots."
        )
    xl -= xr * 0.001
    xu += xr * 0.001
    dx = (xu - xl) / (nk - 1)
    n_knots = nk + 2 * PS_DEGREE + 2
    # R's seq(from, to, length.out = n): from + (0:(n - 1)) * by, by = (to - from) / (n - 1), and the last
    # value set to `to` exactly (seq.default).
    lo = xl - dx * (PS_DEGREE + 1)
    hi = xu + dx * (PS_DEGREE + 1)
    by = (hi - lo) / (n_knots - 1)
    knots = lo + np.arange(n_knots, dtype=np.float64) * by
    knots[-1] = hi
    return knots


def ps_knots(x: np.ndarray, k: int, supplied: np.ndarray | None = None) -> np.ndarray:
    """mgcv counterpart: the knot branch of ``smooth.construct.ps.smooth.spec`` (smooth.r), mgcv 1.9-4.

    ``k <- knots[[object$term]]``: with none supplied, :func:`ps_default_knots` over the data range; with two
    values, the same placement over ``[min(k), max(k)]``, which must include the data (``"knot range does not
    include data"``); otherwise the vector is used as it is, and a length other than ``nk + 2 * m[1] + 2``
    (``k + 4`` at ``m = c(2, 2)``) stops (``"there should be ... supplied knots"``).
    """
    x = np.asarray(x, dtype=np.float64)
    if supplied is None:
        return ps_default_knots(x, k)
    supplied = np.asarray(supplied, dtype=np.float64)
    if supplied.size != 2 and np.any(np.diff(supplied) < 0):
        # spline.des sorts the knots before building X, but mgcv keeps object$knots unsorted and
        # Predict.matrix.pspline.smooth reads ll / ul from it; not measured, so refused.
        raise HgamNotImplementedError("ps_knots: unsorted supplied knots on bs='ps' are not ported.")
    if supplied.size == 2:
        if supplied.min() > np.min(x) or supplied.max() < np.max(x):
            raise HgamValidationError("ps_knots: knot range does not include data (mgcv stops here too).")
        return ps_default_knots(supplied, k)
    n_knots = k - PS_DEGREE + 2 * PS_DEGREE + 2
    if supplied.size != n_knots:
        raise HgamValidationError(
            f"ps_knots: there should be {n_knots} supplied knots, not {supplied.size} (mgcv stops here too)."
        )
    return supplied.copy()


def ps_design(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``splines::spline.des(k, x, m[1] + 2)$design`` in ``smooth.construct.ps.smooth.spec``
    (smooth.r), mgcv 1.9-4: the cubic B-spline basis on ``knots`` at ``x``, one column per basis function
    (``len(knots) - 4`` of them). ``x`` must lie in ``[knots[3], knots[-4]]``, as ``spline.des`` requires."""
    x = np.asarray(x, dtype=np.float64)
    knots = np.asarray(knots, dtype=np.float64)
    n_basis = knots.size - _SPLINE_DEGREE - 1
    lo, hi = knots[_SPLINE_DEGREE], knots[-_SPLINE_DEGREE - 1]
    if np.any(x < lo) or np.any(x > hi):
        raise HgamValidationError("ps_design: x lies outside the B-spline's inner knot range.")
    spline = BSpline(knots, np.eye(n_basis), _SPLINE_DEGREE, extrapolate=True)
    return np.asarray(spline(x), dtype=np.float64)


def ps_penalty(k: int) -> np.ndarray:
    """mgcv counterpart: ``crossprod(diff(diag(bs.dim), differences = m[2]))`` in
    ``smooth.construct.ps.smooth.spec`` (smooth.r), mgcv 1.9-4; rank ``k - m[2]``."""
    d = np.diff(np.eye(k, dtype=np.float64), n=PS_DIFFERENCE_ORDER, axis=0)
    return np.asarray(d.T @ d, dtype=np.float64)


def ps_basis(
    x: np.ndarray, k: int, knots: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The **unconstrained** ps design and ``smoothCon``-scaled penalty, and the knots.

    mgcv counterpart: ``smooth.construct.ps.smooth.spec`` (smooth.r), mgcv 1.9-4, with the knots by
    :func:`ps_knots` (``knots`` is the supplied ``knots[[term]]``, or ``None``), then ``smoothCon``'s
    ``scale.penalty``: ``S / (norm(S) / norm(X, "I")^2)``, the same rescaling as
    :func:`~hgam.engine.gam_basis_cr.cr_basis`. mgcv warns when ``x`` has fewer distinct values than ``k``; so
    does this, and, as mgcv does, when a basis function has no data on its support."""
    x = np.asarray(x, dtype=np.float64)
    if k < 4:
        raise HgamValidationError(f"ps_basis: k={k} is too small for a cubic P-spline (k >= 4).")
    knots = ps_knots(x, k, knots)
    design = ps_design(x, knots)
    # mgcv's order: the "no information" warning, then the unique-covariates one.
    if np.any(design.sum(axis=0) == 0.0):
        warnings.warn("there is *no* information about some basis coefficients", stacklevel=2)
    if np.unique(x).size < k:
        warnings.warn("basis dimension is larger than number of unique covariates", stacklevel=2)
    s = ps_penalty(k)
    norm_x = _r_norm_inf(design) ** 2
    if norm_x == 0.0:
        raise HgamComputationError("ps_basis: the design matrix is identically zero.")
    return design, s / (_r_norm_one(s) / norm_x), knots


def ps_predict_design(x: np.ndarray, knots: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``Predict.matrix.pspline.smooth`` (smooth.r), mgcv 1.9-4, at ``deriv = 0`` and no
    ``mono``.

    Inside ``[ll, ul] = [knots[m + 1], knots[length(knots) - m]]`` (``m = m[1] + 1``, R's 1-based indices) the
    B-spline basis; outside it a linear extrapolation from the value and slope of the basis at the nearer end
    (``cbind(1, x - ll) %*% D[1:2, ]``).
    """
    x = np.asarray(x, dtype=np.float64)
    knots = np.asarray(knots, dtype=np.float64)
    m = PS_DEGREE + 1
    ll, ul = knots[m], knots[knots.size - m - 1]
    n_basis = knots.size - _SPLINE_DEGREE - 1
    inside = (x >= ll) & (x <= ul)
    out = np.zeros((x.size, n_basis), dtype=np.float64)
    if inside.any():
        out[inside] = ps_design(x[inside], knots)
    if not inside.all():
        spline = BSpline(knots, np.eye(n_basis), _SPLINE_DEGREE, extrapolate=True)
        slope = spline.derivative(1)
        for end, mask in ((ll, x < ll), (ul, x > ul)):
            if mask.any():
                value = spline(np.array([end]))[0]
                grad = slope(np.array([end]))[0]
                out[mask] = value[None, :] + (x[mask] - end)[:, None] * grad[None, :]
    return out
