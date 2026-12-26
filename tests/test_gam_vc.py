"""``Vc``, the REML Hessian and d(eta)/d(rho) of every REML gam fixture, held to mgcv (``make_fixtures.R``
75c).

mgcv counterparts: ``predict.gam(se.fit = TRUE, unconditional = TRUE)`` (mgcv.r) over ``gam.fit3.post.proc``'s
``Vc`` (gam.fit3.r), ``m$outer.info$hess`` and ``predict(m, type = "lpmatrix") %*% m$db.drho``, mgcv 1.9-4.
The other REML gam fixtures hold ``Vp`` only. Each quantity is compared at mgcv's own smoothing parameters,
from hgam's fit there; the unconditional standard errors also at the smoothing parameters hgam estimates, at
the se gate (1% relative).

Two exceptions, both with ``eta``, edf and the ``Vp``-based se inside their gates:

- an estimated scale with ``select=TRUE`` (:data:`RIDGE`): one smoothing parameter sits on a flat REML ridge,
  and the unconditional se depends on where the search stops on it. mgcv's own moves by up to 6.7% between its
  default ``newton`` tolerance and 1e-9. Those are gated at that tolerance on both sides, and the default
  fits' difference is reported (``docs/DEFERRED.md``);
- ``fs``, ``t2`` and rank-deficient fits, whose ``Vc`` hgam refuses (:data:`REFUSED`).

A ``cs`` basis is compared in either order of its penalty's null pair, which rounding decides in LAPACK
(``docs/DEFERRED.md``; Jonathan, PR #61 Q1): the order is part of the penalty, so it moves the Hessian too.
"""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import FIXTURES  # honours HGAM_FIXTURE_DIR

from hgam.engine import gam_basis_cr
from hgam.engine.gam_basis_cr import cs_shrink_penalty
from hgam.engine.gam_derivatives import d_eta_d_rho, newton_working_weights
from hgam.engine.gam_fit import penalized_irls_general
from hgam.engine.gam_model import resolve_family
from hgam.engine.gam_reml_hessian import reml_score_hessian, reml_score_hessian_joint
from hgam.engine.gam_vcov import coefficient_covariance, linear_predictor_se
from hgam.errors import HgamComputationError, HgamNotImplementedError, HgamRankDeficiencyWarning
from hgam.frontend.api import GamFit, gam

SE_RTOL = 1e-2
AT_SP_TOL = 1e-5
"""At mgcv's smoothing parameters, relative: far inside the 1% gate, so it shows a wrong term in ``Vc``."""
HESS_TOL = 1e-6
"""``newton``'s ``conv.tol``, as in ``test_gam_rho_derivatives``."""

RECORDED = 93
"""Fits in section 75c."""

RIDGE = ("gam_gaussian_cr_select_reml", "gam_gamma_log_cr_select_reml", "gam_gamma_inverse_cr_select_reml")
REFUSED = {
    "fs term": (
        "gam_binomial_cloglog_fs_reml",
        "gam_binomial_cloglog_cr_fs_reml",
        "gam_binomial_cloglog_factor_fs_reml",
        "gam_binomial_cloglog_fs_select_reml",
        "gam_binomial_cloglog_cr_fs_select_reml",
        "gam_binomial_cloglog_fs_re_reml",
    ),
    "t2": (
        "gam_binomial_cloglog_t2_reml",
        "gam_binomial_cloglog_factor_t2_reml",
        "gam_binomial_cloglog_t2_select_reml",
        "gam_binomial_cloglog_factor_t2_select_reml",
    ),
    "pivoted-out": ("gam_binomial_cloglog_f_sz_reml", "gam_binomial_cloglog_two_sz_reml"),
}
NOT_PORTED = (
    "gam_binomial_cloglog_fs_tp_reml",
    "gam_binomial_cloglog_tp_fs_tp_reml",
    "gam_binomial_cloglog_tp_fs_tp_select_reml",
)
"""fs on a tp base: hgam refuses the model."""
_REFUSED_NAMES = {name for names in REFUSED.values() for name in names}


def _held() -> list[str]:
    """Every fit section 75c recorded that hgam fits and gives a ``Vc`` for. A record holding ``no_vc`` is one
    mgcv itself has no ``Vc`` for: its search ended in "step failed", which on section 11b's fit depends on
    the machine (``record75``). The committed file has none."""
    with (FIXTURES / "gam_unconditional_se.json").open() as fh:
        fits = json.load(fh)["fits"]
    return [
        name
        for name, fit in fits.items()
        if name not in _REFUSED_NAMES and name not in NOT_PORTED and "no_vc" not in fit
    ]


def _fit(fx: dict, name: str, **kwargs) -> tuple[GamFit, dict[str, np.ndarray]]:
    rows = fx["data"]
    data: dict[str, np.ndarray] = {}
    for col in rows[0]:
        values = [r[col] for r in rows]
        data[col] = np.asarray(values) if isinstance(values[0], str) else np.asarray(values, dtype=np.float64)
    formula = fx["formula"].replace("'", '"')
    if "log(expo)" in formula:
        data["log_expo"] = np.log(data["expo"])
        formula = formula.replace("log(expo)", "log_expo")
    knots = {"x": fx["knots_in"]} if "knots_in" in fx else (fx.get("knots") or None)
    family = fx["family"].replace("'", '"')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HgamRankDeficiencyWarning)
        fit = gam(
            formula,
            data,
            family,
            weights="n" if "binomial" in family else None,
            method="REML",
            select="select" in name,
            knots=knots,
            **kwargs,
        )
    return fit, data


def _swapped_shrink(s: np.ndarray, shrink: float) -> np.ndarray:
    """``cs_shrink_penalty`` with its null pair in the other order (section 33's ``csswap``)."""
    out = cs_shrink_penalty(s, shrink)
    values, vectors = np.linalg.eigh(out)  # ascending: shrink^2 and shrink times the smallest positive one
    step = values[1] - values[0]
    return out + step * (np.outer(vectors[:, 0], vectors[:, 0]) - np.outer(vectors[:, 1], vectors[:, 1]))


def _at_mgcv_sp(fit: GamFit, ref: dict) -> dict[str, np.ndarray]:
    """The Hessian, d(eta)/d(rho) and (full rank) the unconditional se from hgam's fit at mgcv's ``sp``."""
    x, penalties = fit.design["x"], fit.design["penalty_blocks"]
    family = resolve_family(fit.model.family, fit.model.link)
    sp = np.asarray(ref["sp"], dtype=np.float64)
    data = {"offset": fit.offset, "weights": fit.prior_weights}
    inner = penalized_irls_general(
        x, fit.y, family=family, penalty=sum(lam * s for lam, s in zip(sp, penalties, strict=True)), **data
    )
    hessian = reml_score_hessian if family.dispersion_fixed else reml_score_hessian_joint
    weights = newton_working_weights(family, fit.y, inner.eta, inner.mu, fit.prior_weights)
    cov = coefficient_covariance(
        y=fit.y,
        x=x,
        family=family,
        penalty_blocks=penalties,
        log10_lambda=np.log10(sp),
        coef=inner.coef,
        scale=float(ref["sig2"]),
        unconditional=True,
        **data,
    )
    return {
        "hess": hessian(fit.y, x, family, inner.coef, penalties, sp, **data),
        "deta": d_eta_d_rho(x, penalties, weights, inner.coef, np.log(sp)).T,
        "se": linear_predictor_se(x, cov.vc),
    }


@pytest.mark.parametrize("name", _held())
def test_unconditional_se_hessian_and_deta_drho_match_mgcv(
    load_fixture, margin, monkeypatch, name: str
) -> None:
    ref = load_fixture("gam_unconditional_se")["fits"][name]
    fit, data = _fit(load_fixture(name), name)
    rows = np.asarray(ref["rows"]) - 1
    want_se = np.asarray(ref["se_unconditional"], dtype=np.float64)
    fixture = "gam_unconditional_se"

    want = np.asarray(ref["hess"], dtype=np.float64)
    # Scaled by the diagonal, no entry of which counts as less than 1% of the largest smoothing parameter's:
    # on a flat ridge the entry is a small difference of terms of order one, so its own rounding (4e-10 where
    # it is 5e-4) moves with the BLAS and the processor.
    diag = np.abs(np.diag(want))
    d = np.sqrt(np.maximum(diag, 0.01 * diag[: len(np.atleast_1d(ref["sp"]))].max()))
    want_deta = np.asarray(ref["deta_drho"], dtype=np.float64).reshape(rows.size, -1)

    def misses(candidate: GamFit) -> tuple[float, float, float]:
        got = _at_mgcv_sp(candidate, ref)
        return (
            float(np.max(np.abs(got["hess"] - want) / np.outer(d, d))),
            float(np.max(np.abs(got["deta"][rows] - want_deta)) / np.max(np.abs(want_deta))),
            float(np.max(np.abs(got["se"][rows] / want_se - 1.0))),
        )

    hess_miss, deta_miss, se_miss = misses(fit)
    if any(t.basis == "cr" and t.shrink is not None for t in fit.model.terms) and hess_miss >= HESS_TOL:
        with monkeypatch.context() as patch:
            patch.setattr(gam_basis_cr, "cs_shrink_penalty", _swapped_shrink)
            fit, _ = _fit(load_fixture(name), name)  # also the one compared at its own sp below
            hess_miss, deta_miss, se_miss = misses(fit)
    margin("gam Vc", "REML Hessian at mgcv's sp, scaled", hess_miss, "1e-06", fixture)
    margin("gam Vc", "d(eta)/d(rho) at mgcv's sp, max rel", deta_miss, "1e-06", fixture)
    margin("gam Vc", "unconditional se at mgcv's sp, max rel", se_miss, "1e-05", fixture)
    assert hess_miss < HESS_TOL
    assert deta_miss < HESS_TOL
    assert se_miss < AT_SP_TOL

    _, se = fit.predict(data, se_fit=True, unconditional=True)
    miss = float(np.max(np.abs(se[rows] / want_se - 1.0)))
    if name in RIDGE:
        margin("gam Vc", f"unconditional se, {name}, default conv.tol", miss, "reported", fixture)
        return
    margin("gam Vc", "unconditional se at the estimated sp, max rel", miss, "1% rel", fixture)
    assert miss < SE_RTOL


def test_the_committed_records_all_hold_a_vc() -> None:
    """A fit can be missing from a regenerated file, never from the committed one."""
    path = Path(__file__).parent / "fixtures" / "gam_unconditional_se.json"
    fits = json.loads(path.read_text())["fits"]
    assert len(fits) == RECORDED
    assert not [name for name, fit in fits.items() if "no_vc" in fit]


@pytest.mark.parametrize("name", RIDGE)
def test_on_a_flat_ridge_the_tight_fits_agree(load_fixture, margin, name: str) -> None:
    tight = load_fixture("gam_unconditional_se")["fits"][name]["tight"]
    rows = np.asarray(load_fixture("gam_unconditional_se")["fits"][name]["rows"]) - 1
    fit, data = _fit(load_fixture(name), name, control={"newton": {"conv.tol": 1e-9}})
    _, se = fit.predict(data, se_fit=True, unconditional=True)
    miss = float(np.max(np.abs(se[rows] / np.asarray(tight["se_unconditional"]) - 1.0)))
    margin(
        "gam Vc",
        "unconditional se on a ridge, conv.tol 1e-9, max rel",
        miss,
        "1% rel",
        "gam_unconditional_se",
    )
    margin("gam Vc", f"mgcv's own change, {name}", tight["change"], "reported", "gam_unconditional_se")
    assert miss < SE_RTOL


@pytest.mark.parametrize(
    ("reason", "name"), [(reason, name) for reason, names in REFUSED.items() for name in names]
)
def test_vc_is_refused_where_mgcvs_is_not_identified_or_not_ported(
    load_fixture, reason: str, name: str
) -> None:
    fit, data = _fit(load_fixture(name), name)
    for call in (
        lambda: fit.vcov(unconditional=True),
        lambda: fit.predict(data, se_fit=True, unconditional=True),
    ):
        with pytest.raises((HgamComputationError, HgamNotImplementedError), match=reason):
            call()
