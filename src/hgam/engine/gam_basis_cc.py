"""The cyclic cubic regression spline, ``s(x, bs="cc")``: a cubic spline on ``k`` knots whose value, slope and
curvature match at the two end knots, so the first and last knot carry one coefficient (``k - 1`` columns).

mgcv counterpart: ``smooth.construct.cc.smooth.spec`` (with its local ``getBD``), ``place.knots``, ``cwrap``
and ``Predict.matrix.cyclic.smooth`` (smooth.r), mgcv 1.9-4, with knots placed or supplied. ``smoothCon`` then
applies ``scale.penalty`` and the ``colMeans(X)`` sum-to-zero constraint, exactly as for cr
(:func:`hgam.engine.gam_basis_cr.absorb_sum_to_zero_constraint`).

R's ``solve(B, D)`` (LAPACK ``dgesv``) is ``numpy.linalg.solve`` (the same LAPACK routine).
"""

import numpy as np

from hgam.engine.gam_basis_cr import _r_norm_inf, _r_norm_one
from hgam.errors import HgamComputationError, HgamValidationError

__all__ = [
    "CC_MIN_K",
    "cc_basis",
    "cc_bd",
    "cc_knots",
    "cc_predict_design",
    "cc_wrap",
    "place_knots",
]

CC_MIN_K = 4
"""``smooth.construct.cc.smooth.spec`` raises ``bs.dim`` below 4 to 4 with a warning; hgam refuses instead."""


def place_knots(x: np.ndarray, nk: int) -> np.ndarray:
    """mgcv counterpart: ``place.knots`` (smooth.r), mgcv 1.9-4.

    ``nk`` knots spread evenly through the sorted unique values of ``x``, the end knots at the extremes:
    knot ``i`` (``i = 2, ..., nk - 1``) interpolates between the unique values at index
    ``floor(delta * (i - 1)) + 1`` and the next one, with ``delta = (n - 1) / (nk - 1)``.
    """
    xu = np.unique(np.asarray(x, dtype=np.float64))
    n = xu.size
    if nk > n:
        raise HgamValidationError("place_knots: more knots than unique data values is not allowed.")
    if nk < 2:
        raise HgamValidationError("place_knots: too few knots.")
    if nk == 2:
        return np.array([xu[0], xu[-1]], dtype=np.float64)
    delta = (n - 1) / (nk - 1)
    steps = delta * np.arange(1, nk - 1, dtype=np.float64)
    lbi = np.floor(steps).astype(np.int64) + 1  # R's 1-based lower interval bound index
    frac = steps + 1 - lbi
    knots = np.zeros(nk, dtype=np.float64)
    knots[0] = xu[0]
    knots[-1] = xu[-1]
    # x[lbi] and x.shift[lbi] = x[lbi + 1], 1-based.
    knots[1:-1] = xu[lbi - 1] * (1 - frac) + xu[lbi] * frac
    return knots


def cc_bd(knots: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """mgcv counterpart: the local ``getBD`` of ``smooth.construct.cc.smooth.spec`` and ``BD <- solve(B, D)``
    (smooth.r), mgcv 1.9-4.

    Returns ``(B, D, BD)``, each ``(k - 1, k - 1)``: ``B m = D p`` ties the second derivatives ``m`` at the
    knots (all but the last) to the values ``p`` (Lancaster and Salkauskas, section 4.7, wrapped for
    periodicity).
    """
    knots = np.asarray(knots, dtype=np.float64)
    h = np.diff(knots)
    n = knots.size - 1
    if n < 3:
        raise HgamValidationError(f"cc_bd: {knots.size} knots; a cyclic cubic spline needs at least 4.")
    if np.any(h <= 0.0):
        raise HgamValidationError("cc_bd: the knots must be strictly increasing.")
    b = np.zeros((n, n), dtype=np.float64)
    d = np.zeros((n, n), dtype=np.float64)
    b[0, 0] = (h[n - 1] + h[0]) / 3
    b[0, 1] = h[0] / 6
    b[0, n - 1] = h[n - 1] / 6
    d[0, 0] = -(1 / h[0] + 1 / h[n - 1])
    d[0, 1] = 1 / h[0]
    d[0, n - 1] = 1 / h[n - 1]
    for i in range(1, n - 1):
        b[i, i - 1] = h[i - 1] / 6
        b[i, i] = (h[i - 1] + h[i]) / 3
        b[i, i + 1] = h[i] / 6
        d[i, i - 1] = 1 / h[i - 1]
        d[i, i] = -(1 / h[i - 1] + 1 / h[i])
        d[i, i + 1] = 1 / h[i]
    b[n - 1, n - 2] = h[n - 2] / 6
    b[n - 1, n - 1] = (h[n - 2] + h[n - 1]) / 3
    b[n - 1, 0] = h[n - 1] / 6
    d[n - 1, n - 2] = 1 / h[n - 2]
    d[n - 1, n - 1] = -(1 / h[n - 2] + 1 / h[n - 1])
    d[n - 1, 0] = 1 / h[n - 1]
    return b, d, np.linalg.solve(b, d)


def cc_wrap(x0: float, x1: float, x: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``cwrap`` (smooth.r), mgcv 1.9-4: map ``x`` onto ``[x0, x1]`` periodically. R's
    ``%%`` is the floored modulus, as ``numpy.mod`` is for a positive period."""
    x = np.array(x, dtype=np.float64, copy=True)
    h = x1 - x0
    above = x > x1
    if above.any():
        x[above] = x0 + np.mod(x[above] - x1, h)
    below = x < x0
    if below.any():
        x[below] = x1 - np.mod(x0 - x[below], h)
    return x


def cc_predict_design(x: np.ndarray, knots: np.ndarray, bd: np.ndarray) -> np.ndarray:
    """mgcv counterpart: ``Predict.matrix.cyclic.smooth`` and its local ``pred.mat`` (smooth.r), mgcv 1.9-4.

    Each ``x`` (wrapped by :func:`cc_wrap` when any lies outside the knots) falls in the interval ending at
    the first knot not below it; the row is the cubic spline's value in terms of the knot values, with the
    last knot identified with the first.
    """
    x = np.asarray(x, dtype=np.float64)
    knots = np.asarray(knots, dtype=np.float64)
    if x.size < 1:
        raise HgamValidationError("cc_predict_design: no data to predict at.")
    n = knots.size
    h = np.diff(knots)
    if np.max(x) > knots[-1] or np.min(x) < knots[0]:
        x = cc_wrap(float(knots[0]), float(knots[-1]), x)
    # for (i in n:2) j[x <= knots[i]] <- i: the smallest 1-based i >= 2 with x <= knots[i].
    j = np.maximum(np.searchsorted(knots, x, side="left"), 1)  # 0-based right knot index
    j1 = j - 1  # 0-based left knot index, also hj
    j = np.where(j == n - 1, 0, j)
    eye = np.eye(n - 1, dtype=np.float64)
    hj = h[j1]
    right = knots[j1 + 1] - x
    left = x - knots[j1]
    out = (
        bd[j1] * (right**3 / (6 * hj))[:, None]
        + bd[j] * (left**3 / (6 * hj))[:, None]
        - bd[j1] * (hj * right / 6)[:, None]
        - bd[j] * (hj * left / 6)[:, None]
        + eye[j1] * (right / hj)[:, None]
        + eye[j] * (left / hj)[:, None]
    )
    return np.asarray(out, dtype=np.float64)


def cc_knots(x: np.ndarray, k: int, supplied: np.ndarray | None = None) -> np.ndarray:
    """mgcv counterpart: the knot branch of ``smooth.construct.cc.smooth.spec`` (smooth.r), mgcv 1.9-4.

    ``k <- knots[[object$term]]``: with none supplied, ``place.knots(x, nk)``; with two values (a range),
    ``place.knots(c(k, x), nk)``, so the range's ends join ``x``'s unique values; otherwise the supplied
    vector is used as it is, and a length other than ``nk`` stops (``"number of supplied knots != k for a cc
    smooth"``).
    """
    x = np.asarray(x, dtype=np.float64)
    if supplied is None:
        return place_knots(x, k)
    supplied = np.asarray(supplied, dtype=np.float64)
    if supplied.size == 2:
        return place_knots(np.concatenate([supplied, x]), k)
    if supplied.size != k:
        raise HgamValidationError(
            f"cc_knots: {supplied.size} supplied knots != k ({k}) for a cc smooth (mgcv stops here too)."
        )
    return supplied.copy()


def cc_basis(
    x: np.ndarray, k: int, knots: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The **unconstrained** cc design ``(n, k - 1)`` and ``smoothCon``-scaled penalty, the knots and ``BD``.

    mgcv counterpart: ``smooth.construct.cc.smooth.spec`` (smooth.r), mgcv 1.9-4: the knots by
    :func:`cc_knots` (``knots`` is the supplied ``knots[[term]]``, or ``None``), the penalty ``t(D) %*% BD``
    made exactly symmetric, the design ``Predict.matrix.cyclic.smooth`` (``x`` outside the knots wrapped by
    ``cwrap``); then ``smoothCon``'s ``scale.penalty``, ``S / (norm(S) / norm(X, "I")^2)``, as
    :func:`~hgam.engine.gam_basis_cr.cr_basis`.
    """
    x = np.asarray(x, dtype=np.float64)
    if k < CC_MIN_K:
        raise HgamValidationError(
            f"cc_basis: k={k}; a cyclic cubic spline needs k >= {CC_MIN_K} "
            "(mgcv raises it to 4 with a warning)."
        )
    knots = cc_knots(x, k, knots)
    _, d, bd = cc_bd(knots)
    s = d.T @ bd
    s = (s + s.T) / 2
    design = cc_predict_design(x, knots, bd)
    norm_x = _r_norm_inf(design) ** 2
    if norm_x == 0.0:
        raise HgamComputationError("cc_basis: the design matrix is identically zero.")
    return design, s / (_r_norm_one(s) / norm_x), knots, bd
