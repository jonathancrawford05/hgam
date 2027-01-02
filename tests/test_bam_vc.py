"""``Vc`` of a discrete ``bam``, held to mgcv 1.9-4 (``make_fixtures.R`` section 76, and section 20's exit
fit).

mgcv counterpart: the "sp uncertainty correction" block of ``bgam.fitd`` (bam.r) over ``Sl.fitChol``'s ``db``
and ``hess`` (fast-REML.r), as ``vcov(b, unconditional = TRUE)`` (``vcov.gam``, mgcv.r) returns it. hgam:
``hgam.engine.gam_vcov.performance_iteration_covariance`` and ``bam_fitd``'s ``db_drho``.

- 76c: the correction alone, at the smoothing parameters, coefficients and ``X'WX`` of mgcv's own last update:
1e-8;
- 76a and 76b: every discrete bam fixture and the production frame's fits, end to end: the unconditional se at
  the se gate (1% relative).

mgcv's ``predict`` on a ``bam`` ignores ``unconditional = TRUE``; hgam's does not, and is held to
``predict.gam`` called on the same object, which gives the se from ``Vc``.
"""

import dataclasses
import importlib.util
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from conftest import FIXTURES  # honours HGAM_FIXTURE_DIR
from test_gam_vc import _swapped_shrink

import hgam
from hgam.engine import gam_basis_cr
from hgam.engine.gam_vcov import performance_iteration_covariance
from hgam.errors import HgamRankDeficiencyWarning, HgamValidationError
from hgam.frontend.api import Factor, GamFit, gam
from hgam.frontend.bam_fitd import _fit_chol, initial_repara, penalty_block_structure

SE_RTOL = 1e-2
FIXTURE = "bam_discrete_unconditional_se"
BENCH = Path(__file__).resolve().parent.parent / "benchmarks"


def _load(name: str) -> dict:
    with (FIXTURES / f"{name}.json").open() as fh:
        return json.load(fh)


def _columns(fx: dict) -> dict[str, object]:
    levels = _load("bam_discrete_exit_summary")["levels"] if fx.get("weights") == "ExposCnt" else {}
    data: dict[str, object] = {}
    for col in fx["data"][0]:
        values = [r[col] for r in fx["data"]]
        if col in levels:
            data[col] = Factor(values, levels[col])
        else:
            data[col] = np.asarray(values) if isinstance(values[0], str) else np.asarray(values, dtype=float)
    return data


def _rows(data: dict[str, object], rows: np.ndarray) -> dict[str, object]:
    return {
        k: Factor([v.values[i] for i in rows], v.levels) if isinstance(v, Factor) else np.asarray(v)[rows]
        for k, v in data.items()
    }


def _fit(name: str, fx: dict, data: dict[str, object]) -> GamFit:
    family = fx["family"].replace("'", '"')
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", HgamRankDeficiencyWarning)
        return gam(
            fx["formula"].replace("'", '"'),
            data,
            family,
            weights=fx.get("weights", "n") if "binomial" in family else None,
            method="fREML",
            discrete=True,
            select="select" in name or bool(fx.get("select")),
            knots={"x": fx["knots_in"]} if "knots_in" in fx else (fx.get("knots") or None),
        )


def _case_names() -> list[str]:
    return list(_load(FIXTURE)["fits"])


def _misses(fit: GamFit, newdata: dict[str, object], ref: dict, **kwargs) -> tuple[float, float]:
    """The largest relative miss of the unconditional se, and of the variance ``Vc`` adds to ``Vp``'s on its
    own largest value (on some fits it adds 2% or less, so the se alone would hardly see it left out)."""
    want, want_vp = (np.asarray(ref[k], dtype=np.float64) for k in ("se_unconditional", "se"))
    _, se = fit.predict(newdata, se_fit=True, unconditional=True, **kwargs)
    _, se_vp = fit.predict(newdata, se_fit=True, **kwargs)
    added, want_added = se**2 - se_vp**2, want**2 - want_vp**2
    return float(np.max(np.abs(se / want - 1.0))), float(
        np.max(np.abs(added - want_added)) / np.max(want_added)
    )


def _check(margin, misses: list[tuple[float, float]], fixture: str) -> None:
    se, added = (max(column) for column in zip(*misses, strict=True))
    margin("bam Vc", "unconditional se, max rel", se, "1% rel", fixture)
    margin("bam Vc", "variance added by Vc, max rel", added, "1% rel", fixture)
    assert se < SE_RTOL
    assert added < SE_RTOL


@pytest.mark.parametrize("name", _case_names())
def test_unconditional_se_meets_the_se_gate(margin, monkeypatch, name: str) -> None:
    """76a. ``predict`` over the binned design and over the model matrix (``discrete=False``) alike."""
    fx, ref = _load(name), _load(FIXTURE)["fits"][name]
    data = _columns(fx)
    newdata = _rows(data, np.asarray(ref["rows"]) - 1)

    def misses(fit: GamFit) -> list[tuple[float, float]]:
        return [_misses(fit, newdata, ref), _misses(fit, newdata, ref, discrete=False)]

    found = misses(_fit(name, fx, data))
    if "_cs" in name:  # in either order of its null pair, as test_gam_vc
        with monkeypatch.context() as patch:
            patch.setattr(gam_basis_cr, "cs_shrink_penalty", _swapped_shrink)
            found = min(found, misses(_fit(name, fx, data)), key=max)
    _check(margin, found, FIXTURE)


@pytest.mark.parametrize("name", ["cr", "cr_select"])
def test_the_correction_at_mgcvs_last_update(margin, name: str) -> None:
    """76c. ``Sl.fitChol`` at mgcv's ``sp`` and ``X'WX``, with ``X'Wz = (X'WX + S) beta``: Hessian, db, Vc."""
    fixture = _load("bam_discrete_vc")
    ref = fixture["fits"][name]
    fx = _load("bam_discrete_gaussian_cr")
    fit = gam(
        fixture["formula"].replace("'", '"'),
        _columns(fx),
        "gaussian",
        method="fREML",
        discrete=True,
        select=ref["select"],
    )
    penalties = fit.design["penalty_blocks"]
    rho, xwx, coef = np.log(ref["sp"]), np.asarray(ref["xwx"]), np.asarray(ref["coef"])
    f = (xwx + sum(lam * s for lam, s in zip(np.exp(rho), penalties, strict=True))) @ coef
    rep = initial_repara(penalties, penalty_block_structure(penalties))  # bgam.fitd's coordinates
    prop = _fit_chol(
        rep.hessian(xwx),
        rep.score(f),
        rep.penalty_blocks,
        rep.structure,
        rho,
        0.0,
        log_phi=float(np.log(ref["sig2"])),
        phi_fixed=False,
        yy=float(coef @ f) + 2.0 * ref["sig2"] * ref["hess"][-1][-1],  # hess[phi, phi] = rss.bSb / (2 phi)
        nobs=len(fx["data"]),
    )
    db = rep.coef(prop.db)
    cov = performance_iteration_covariance(np.asarray(ref["Vp"]), db, prop.hess, ref["sig2"])
    want = np.asarray(ref["Vc"]) - np.asarray(ref["Vp"])
    for what, got, expected in (
        ("Hessian", prop.hess, np.asarray(ref["hess"])),
        ("d(beta)/d(rho)", db, np.asarray(ref["db_drho"])),
        ("Vc - Vp", cov.vc - cov.vp, want),
    ):
        miss = float(np.max(np.abs(got - expected)) / np.max(np.abs(expected)))
        margin("bam Vc", f"{what} at mgcv's last update, max rel", miss, "1e-08", "bam_discrete_vc")
        assert miss < 1e-8


PRODUCTION = {
    "two_re": ("deaths ~ Smoke + s(age, bs='cr') + s(company, bs='re') + s(company_treaty, bs='re')", {}),
    "re_numeric_by": (
        "deaths ~ Smoke + s(age, bs='cr') + s(company, bs='re') + s(company, bs='re', by=prefWO)",
        {},
    ),
    "ordered_by": (
        "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke_o, bs='cr', m=1) + s(duration, bs='cr')",
        {},
    ),
    "fixed_scale": (
        "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke_o, bs='cr', m=1) + s(duration, bs='cr')",
        {"scale": 1.25},
    ),
    "offset_weights": (
        "deaths ~ Smoke + Pfd_NTelite_Eff + s(age, bs='cr') + s(company, bs='re')",
        {"scale": 1.25, "weights": "exposure_adj"},
    ),
}


@pytest.mark.parametrize("name", list(PRODUCTION))
def test_unconditional_se_on_the_production_frame(margin, name: str) -> None:
    """76b."""
    fixture = _load("bam_discrete_unconditional_se_production")
    ref = fixture["fits"][name]
    spec = importlib.util.spec_from_file_location("bench_production_frame_vc", BENCH / "production_frame.py")
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    data = pf.frame(int(fixture["n"]), int(fixture["companies"]), int(fixture["treaties"]))
    formula, kwargs = PRODUCTION[name]
    fit = hgam.bam(formula + " + offset(log_exposure_adj)", data, "quasipoisson", discrete=True, **kwargs)
    rows = np.asarray(ref["rows"]) - 1
    misses = _misses(fit, {k: pf._rows(v, rows) for k, v in data.items()}, ref)
    _check(margin, [misses], "bam_discrete_unconditional_se_production")


def test_a_hand_built_fit_without_the_correction_is_refused() -> None:
    fx = _load("bam_discrete_gaussian_cr")
    fit = dataclasses.replace(_fit("bam_discrete_gaussian_cr", fx, _columns(fx)), db_drho=None)
    with pytest.raises(HgamValidationError, match="db_drho"):
        fit.vcov(unconditional=True)
