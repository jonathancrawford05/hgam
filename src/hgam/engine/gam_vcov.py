"""Coefficient covariance and pointwise standard errors for ``EngineGAMFit`` —
preview epic Slice P2 (``docs/PLAN_gam_parity_preview.md``, ADR-250).

**Nothing here is a new numeric formula.** This module composes pieces already
verified against ``mgcv`` at tier 3 and assembles what ``mgcv`` calls ``Vp`` and
``Vc``:

* ``Vp = phi (XᵀWX + S_lambda)⁻¹`` — the Bayesian posterior covariance of the
  coefficients (``m$Vp``, ``vcov(m)``), with ``W`` the Fisher (expected) working
  weights, as mgcv's ``gdi1`` forms ``rV`` (the observed-Hessian weights of
  :func:`~hgam.engine.gam_derivatives.newton_working_weights` enter only
  ``dbeta/drho``), and ``phi`` the fit's scale;
* ``Vc = Vp + J Vrho Jᵀ + phi V''`` — ``gam.fit3.post.proc``'s smoothing-parameter-uncertainty
  correction (:func:`~hgam.engine.gam_uncertainty.unconditional_covariance`), fed by the exact REML
  Hessian that the Newton search already computes
  (:func:`~hgam.engine.gam_reml_hessian.reml_score_hessian`, or for an estimated scale
  :func:`~hgam.engine.gam_reml_hessian.reml_score_hessian_joint`). As in mgcv, ``V''`` leaves out the
  change of the working weights with ``rho``. Held to mgcv by ``make_fixtures.R`` section 75.

**Where the scale is applied (PLAN P2's third bullet).**
``unconditional_covariance`` works on the unit-dispersion basis: its
``first_order`` is scale-free and its ``second_order`` is linear in ``phi``
(its docstring, PR #207 review). So here ``Vp = phi * V_unit``,
``Vc = Vp + first_order + phi * second_order``. ``phi`` is ``1`` for a
fixed-dispersion family (Poisson, binomial) and the Fletcher estimate
(:attr:`~hgam.engine.gam_dispersion.DispersionEstimates.fletcher`) for a
free-scale one — the estimate ADR-248's dispersion work established as
``mgcv``'s ``m$scale`` under REML.

**Standard errors** are ``sqrt(rowSums((X_new @ V) * X_new))`` on the link scale
(``mgcv``'s ``predict.gam(se.fit=TRUE)``); on the response scale the delta
method multiplies by ``|dmu/deta|``, exactly as ``predict.gam`` does. An offset
is a known constant and contributes no variance.

Plateau blocks: on a ``select=TRUE`` fit a block at large ``lambda`` makes the
``rho`` Hessian near-singular. ``Vp`` is unaffected (it does not use the
Hessian); ``Vc`` inverts it — unregularised for the first-order term and with
``mgcv``'s own ``0.1`` ridge for the second (``MGCV_RHO_RIDGE``), eigenvalues at or below zero set to zero
first, as ``mgcv`` does (:func:`~hgam.engine.gam_uncertainty.rho_covariance`).
"""

from dataclasses import dataclass

import numpy as np

from hgam.engine.gam_derivatives import (
    d_beta_d_rho,
    newton_working_weights,
)
from hgam.engine.gam_family import Family
from hgam.engine.gam_reml_hessian import reml_score_hessian, reml_score_hessian_joint
from hgam.engine.gam_uncertainty import rho_covariance, unconditional_covariance
from hgam.errors import HgamComputationError, HgamValidationError

__all__ = [
    "CoefficientCovariance",
    "coefficient_covariance",
    "linear_predictor_se",
    "performance_iteration_covariance",
    "variance_se",
]


@dataclass(frozen=True)
class CoefficientCovariance:
    """``Vp`` and the pieces of ``Vc``, kept separable."""

    vp: np.ndarray
    """``phi (XᵀWX + S_lambda)⁻¹`` — ``mgcv``'s ``m$Vp`` / ``vcov(m)``."""
    first_order: np.ndarray | None
    """``J Vrho Jᵀ`` (scale-free); ``None`` unless ``unconditional=True``."""
    second_order: np.ndarray | None
    """``phi V''``, already scaled; ``None`` unless ``unconditional=True``, and for a performance iteration,
    whose ``Vc`` has no such term."""
    scale: float

    @property
    def vc(self) -> np.ndarray:
        """``Vp + J Vrho Jᵀ + phi V''`` — ``mgcv``'s ``vcov(m, unconditional=TRUE)``."""
        if self.first_order is None:
            raise HgamValidationError(
                "CoefficientCovariance.vc: the unconditional correction was not computed "
                "(coefficient_covariance was called with unconditional=False)."
            )
        vc = self.vp + self.first_order
        return np.asarray(vc if self.second_order is None else vc + self.second_order, dtype=np.float64)


def coefficient_covariance(
    *,
    y: np.ndarray,
    x: np.ndarray,
    family: Family,
    penalty_blocks: tuple[np.ndarray, ...],
    log10_lambda: np.ndarray,
    coef: np.ndarray,
    offset: np.ndarray | None,
    weights: np.ndarray | None,
    scale: float,
    unconditional: bool,
) -> CoefficientCovariance:
    """``Vp`` and, when asked, the eq. (7) correction, at a converged fit.

    Args:
        y, x, family, penalty_blocks, coef, offset, weights: the fit's own data.
        log10_lambda: ``log10(lambda)`` per block (the fit's ``log_lambda``).
        scale: ``phi`` — ``1.0`` for a fixed-dispersion family.
        unconditional: also build the Wood-Pya-Säfken correction.

    Raises:
        HgamValidationError: non-finite or non-positive ``scale``.
        HgamComputationError: ``XᵀWX + S_lambda`` not positive definite.
    """
    if not np.isfinite(scale) or scale <= 0.0:
        raise HgamValidationError(
            f"coefficient_covariance: the scale must be finite and positive, got {scale!r} "
            "(a free-scale fit with no residual degrees of freedom has no covariance)."
        )
    n, p = x.shape
    lambdas = 10.0 ** np.asarray(log10_lambda, dtype=np.float64)
    off = np.zeros(n, dtype=np.float64) if offset is None else np.asarray(offset, dtype=np.float64)
    eta = off + x @ coef
    mu = family.link.linkinv(eta)
    w_newton = newton_working_weights(family, y, eta, mu, weights)
    # mgcv's gdi1 (gdi.c, mgcv 1.9-4) forms rV, and so Vp = rV rV' scale, from the Fisher weights wf
    # ("get rV and K using E(W)") even on the full-Newton path of a non-canonical link; the Newton weights
    # enter only dbeta/drho below. The two coincide for a canonical link.
    prior = np.ones(n, dtype=np.float64) if weights is None else np.asarray(weights, dtype=np.float64)
    w_fisher = prior * family.link.mu_eta(eta) ** 2 / family.variance(mu)
    s_total = np.zeros((p, p), dtype=np.float64)
    for lam, block in zip(lambdas, penalty_blocks, strict=True):
        s_total = s_total + lam * block
    information = x.T @ (w_fisher[:, None] * x) + s_total
    eigenvalues = np.linalg.eigvalsh((information + information.T) / 2.0)
    if eigenvalues[0] <= p * np.finfo(np.float64).eps * eigenvalues[-1]:
        raise HgamComputationError(
            "coefficient_covariance: XᵀWX + S_lambda is numerically singular "
            f"(smallest eigenvalue {eigenvalues[0]:.3e} against largest "
            f"{eigenvalues[-1]:.3e}): a direction no term's penalty or data identifies. "
            "A structural cause (a smooth plus a factor-`by` smooth of one covariate) is "
            "pivoted out when the model is fitted (Slice 9, gam_rank_pivot), so what "
            "reaches here is a rank loss that depends on the weights or the fit; a "
            "covariance inverted through that direction would be arbitrary, so none is "
            "returned (ADR-250)."
        )
    v_unit = np.linalg.inv(information)
    v_unit = (v_unit + v_unit.T) / 2.0
    vp = scale * v_unit
    if not unconditional:
        return CoefficientCovariance(vp=vp, first_order=None, second_order=None, scale=scale)

    rho = np.log(lambdas)
    j = d_beta_d_rho(x, penalty_blocks, w_newton, coef, rho)
    if family.dispersion_fixed:
        hessian = reml_score_hessian(
            y, x, family, coef, penalty_blocks, lambdas, offset=offset, weights=weights
        )
    else:
        hessian = reml_score_hessian_joint(
            y, x, family, coef, penalty_blocks, lambdas, offset=offset, weights=weights
        )
    corr = unconditional_covariance(
        v_beta=v_unit,
        design=x,
        dbeta_drho=j,
        dw_drho_all=None,
        penalties=penalty_blocks,
        log_lambda=rho,
        rho_hessian=0.5 * (hessian + hessian.T),
    )
    return CoefficientCovariance(
        vp=vp,
        first_order=corr.first_order,
        second_order=corr.second_order * scale,
        scale=scale,
    )


def performance_iteration_covariance(
    vp: np.ndarray, db_drho: np.ndarray, hessian: np.ndarray, scale: float
) -> CoefficientCovariance:
    """mgcv counterpart: the "sp uncertainty correction" block at the end of ``bgam.fitd`` (bam.r), mgcv
    1.9-4.

    ``Vc = Vp + J Vrho J'`` with ``J`` the fit's ``db.drho`` (``(p, M)``) and ``Vrho`` the leading ``M`` by
    ``M`` block of ``hessian``'s inverse, eigenvalues at or below zero set to zero. ``hessian`` is
    ``outer.info$hess``, both from the last ``Sl.fitChol``; with an estimated scale its last row and column
    are ``log(phi)``, dropped after the inversion. Unlike a REML ``gam``'s ``Vc``
    (:func:`coefficient_covariance`) there is no second-order term, so ``X Vc X'`` does not depend on the
    coefficients' order or on which redundant coefficient the fit dropped."""
    m = db_drho.shape[1]
    v_rho = rho_covariance(hessian)[:m, :m]
    first = db_drho @ v_rho @ db_drho.T
    return CoefficientCovariance(vp=vp, first_order=(first + first.T) / 2.0, second_order=None, scale=scale)


def linear_predictor_se(x_new: np.ndarray, v: np.ndarray) -> np.ndarray:
    """``sqrt(diag(X_new V X_newᵀ))`` without forming the ``n x n`` matrix."""
    return variance_se(np.einsum("ij,jk,ik->i", x_new, v, x_new))


def variance_se(var: np.ndarray) -> np.ndarray:
    """``sqrt(var)`` for the diagonal of ``X V X'``, rounding below zero clipped; a materially negative entry
    is refused."""
    var = np.asarray(var, dtype=np.float64)
    floor = -1.0e-10 * max(1.0, float(np.max(np.abs(var))))
    if np.any(var < floor):
        raise HgamComputationError(
            f"a variance of {float(var.min()):.3e} is materially negative, "
            "so V is not positive semi-definite; clipping it would hide that."
        )
    return np.asarray(np.sqrt(np.maximum(var, 0.0)), dtype=np.float64)
