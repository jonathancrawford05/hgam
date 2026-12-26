"""The derivatives of a REML gam fit in its log smoothing parameters, held to mgcv 1.9-4 (sections 75a, 75b,
75d).

mgcv counterparts: ``gam(method = "REML")$outer.info$hess`` (``REML2``, gam.fit3.r), ``$db.drho`` (gdi.c),
``Vc`` (``gam.fit3.post.proc`` and ``Vb.corr``, gam.fit3.r) and ``gam.reparam`` (gam.fit3.r) over
``get_stableS`` (gdi.c). hgam: ``hgam.engine.gam_reml_hessian``, ``gam_derivatives``, ``gam_uncertainty`` /
``gam_vcov`` and ``gam_reml_appendix_b``.

These replace the comparisons Polaris-re held while the engine lived there (``gam_hessian_conformance``,
``gam_uncertainty_conformance``, ``gam_derivatives_conformance``): the same designs, families and seeds, each
quantity evaluated at mgcv's selected smoothing parameters from hgam's own fit there, and no reference value
read by the code under test. Tolerances:

- a known scale: 1e-8 relative (``docs/PRIORITIES.md``, a fit at fixed smoothing parameters);
- an estimated scale: 1e-7. mgcv's Hessian and ``Vc`` are taken at the ``log(phi)`` its search stopped at,
  hgam's at the stationary one, so those fits run ``newton`` to ``conv.tol = 1e-9``. Polaris-re's was 1e-6
  for every family;
- ``Vc - Vp`` element by element, on its own largest element. Polaris-re allowed 2%, and used mgcv's Hessian.
"""

import numpy as np
import pytest

from hgam.engine.gam_derivatives import d_eta_d_rho, dw_drho, newton_working_weights
from hgam.engine.gam_fit import penalized_irls_general
from hgam.engine.gam_model import resolve_family
from hgam.engine.gam_reml_appendix_b import appendix_b_transform, dlogdet_s_plus_drho, logdet_s_plus
from hgam.engine.gam_reml_hessian import (
    d2log_det_s_plus_drho2,
    reml_score_hessian,
    reml_score_hessian_joint,
    reml_score_hessian_profiled,
)
from hgam.engine.gam_vcov import coefficient_covariance

KNOWN_SCALE_TOL = 1e-8
FREE_SCALE_TOL = 1e-7

CASES = [
    *(
        ("hessian_probe", c)
        for c in (
            "poisson_log",
            "binomial_logit",
            "binomial_cloglog",
            "quasipoisson_log",
            "gaussian_identity",
            "Gamma_log",
            "quasibinomial_logit",
        )
    ),
    *(("vc_probe", c) for c in ("poisson_log", "binomial_logit", "binomial_cloglog")),
]


def _max_rel(got: np.ndarray, ref: np.ndarray) -> float:
    return float(np.max(np.abs(got - ref)) / np.max(np.abs(ref)))


def _scaled(got: np.ndarray, ref: np.ndarray) -> float:
    """The largest difference in units of ``sqrt(H_ii H_jj)``, so a flat direction's tiny curvature is not
    hidden behind the large entries."""
    d = np.sqrt(np.abs(np.diag(ref)))
    return float(np.max(np.abs(got - ref) / np.outer(d, d)))


@pytest.mark.parametrize(("probe", "case"), CASES, ids=[f"{p}-{c}" for p, c in CASES])
def test_hessian_deta_drho_and_vc_match_mgcv(load_fixture, margin, probe: str, case: str) -> None:
    """75a: the outer Hessian, d(eta)/d(rho), Vp and Vc - Vp."""
    fx = load_fixture("gam_rho_derivatives")
    x = np.asarray(fx[probe]["X"], dtype=np.float64)
    penalties = tuple(np.asarray(s, dtype=np.float64) for s in fx["penalties"])
    ref = fx[probe]["cases"][case]
    family = resolve_family(ref["family"], ref["link"])
    y = np.asarray(ref["y"], dtype=np.float64)
    w = np.asarray(ref["weights"], dtype=np.float64)
    sp = np.asarray(ref["sp"], dtype=np.float64)
    fit = penalized_irls_general(
        x, y, family=family, penalty=sum(lam * s for lam, s in zip(sp, penalties, strict=True)), weights=w
    )
    tol = KNOWN_SCALE_TOL if family.dispersion_fixed else FREE_SCALE_TOL

    want = np.asarray(ref["hess"], dtype=np.float64)
    if family.dispersion_fixed:
        hess = reml_score_hessian(y, x, family, fit.coef, penalties, sp, weights=w)
        hess_miss = _scaled(hess, want)
    else:
        # log(phi) is mgcv's last coordinate; the comparable profile Hessian is its Schur complement.
        joint = reml_score_hessian_joint(y, x, family, fit.coef, penalties, sp, weights=w)
        assert joint.shape == want.shape == (3, 3)
        assert _max_rel(joint, want) < tol
        profiled = reml_score_hessian_profiled(y, x, family, fit.coef, penalties, sp, weights=w)
        hess_miss = _scaled(profiled, want[:2, :2] - np.outer(want[:2, 2], want[2, :2]) / want[2, 2])

    deta = d_eta_d_rho(
        x, penalties, newton_working_weights(family, y, fit.eta, fit.mu, w), fit.coef, np.log(sp)
    )
    deta_miss = _max_rel(deta.T, np.asarray(ref["deta_drho"], dtype=np.float64))

    cov = coefficient_covariance(
        y=y,
        x=x,
        family=family,
        penalty_blocks=penalties,
        log10_lambda=np.log10(sp),
        coef=fit.coef,
        offset=None,
        weights=w,
        scale=float(ref["sig2"]),
        unconditional=True,
    )
    vp, vc = np.asarray(ref["Vp"], dtype=np.float64), np.asarray(ref["Vc"], dtype=np.float64)
    vc_miss = _max_rel(cov.vc - cov.vp, vc - vp)

    gate = f"{tol:.0e}"
    margin("rho derivatives", f"REML Hessian, scaled (tol {gate})", hess_miss, gate, "gam_rho_derivatives")
    margin("rho derivatives", f"d(eta)/d(rho), max rel (tol {gate})", deta_miss, gate, "gam_rho_derivatives")
    margin("rho derivatives", f"Vc - Vp, max rel (tol {gate})", vc_miss, gate, "gam_rho_derivatives")
    assert hess_miss < tol
    assert deta_miss < tol
    assert _max_rel(cov.vp, vp) < 1e-8
    assert vc_miss < tol


@pytest.mark.parametrize("case", ["poisson_log", "binomial_logit", "binomial_cloglog"])
def test_derivatives_match_mgcv_refits(load_fixture, margin, case: str) -> None:
    """75b: d(eta)/d(rho) and d(w)/d(rho) against central differences of mgcv's own refits. At the small step
    the two agree to 1e-6 (Polaris-re's tolerance); between the two large steps the miss falls four-fold, as
    the ``h^2`` truncation error of mgcv's differences should and an error in hgam's derivative would not."""
    fx = load_fixture("gam_rho_differences")
    x = np.asarray(fx["X"], dtype=np.float64)
    penalties = tuple(np.asarray(s, dtype=np.float64) for s in fx["penalties"])
    rho = np.asarray(fx["rho"], dtype=np.float64)
    ref = fx["cases"][case]
    family = resolve_family(ref["family"], ref["link"])
    y = np.asarray(ref["y"], dtype=np.float64)
    w = np.asarray(ref["weights"], dtype=np.float64)
    penalty = sum(lam * s for lam, s in zip(np.exp(rho), penalties, strict=True))
    fit = penalized_irls_general(x, y, family=family, penalty=penalty, weights=w)
    assert np.max(np.abs(fit.eta - np.asarray(ref["eta"]))) < 1e-8
    deta = d_eta_d_rho(x, penalties, newton_working_weights(family, y, fit.eta, fit.mu, w), fit.coef, rho)
    dw = dw_drho(family, fit.eta, fit.mu, deta, w)
    for name, got in (("deta_drho", deta), ("dw_drho", dw)):
        miss = {
            d["h"]: float(np.max(np.abs(got.T - np.asarray(d[name], dtype=np.float64))))
            for d in ref["differences"]
        }
        margin(
            "rho derivatives", f"{name} vs mgcv refits, max abs", miss[1e-4], "1e-06", "gam_rho_differences"
        )
        assert miss[1e-4] < 1e-6
        assert 3.5 < miss[1e-2] / miss[5e-3] < 4.5


@pytest.mark.parametrize("case", ["sz_select", "te_select"])
def test_logdet_s_plus_matches_gam_reparam(load_fixture, margin, case: str) -> None:
    """75d: log|S|+ and its derivatives for overlapping penalties with smoothing parameters far apart. Up to
    0.4.0 the first ``sz_select`` row missed mgcv by 0.054 in the gradient."""
    c = load_fixture("gam_reparam_logdet")["cases"][case]
    blocks = tuple(np.asarray(s, dtype=np.float64) for s in c["S"])
    for log_sp, want in zip(c["log_sp"], c["values"], strict=True):
        sp = np.exp(np.asarray(log_sp, dtype=np.float64))
        assert appendix_b_transform(blocks, sp).rank == c["rank"]
        misses = {
            "log|S|+": abs(logdet_s_plus(blocks, sp) - want["det"]),
            "d log|S|+": float(np.max(np.abs(dlogdet_s_plus_drho(blocks, sp) - np.asarray(want["det1"])))),
            "d2 log|S|+": float(
                np.max(np.abs(d2log_det_s_plus_drho2(blocks, sp) - np.asarray(want["det2"])))
            ),
        }
        for name, miss in misses.items():
            margin("gam.reparam", f"{name}, max abs", miss, "1e-08", "gam_reparam_logdet")
            assert miss < 1e-8, (name, log_sp)
