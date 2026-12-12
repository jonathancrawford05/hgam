"""An offset beside prior weights in a discrete ``bam`` (docs/PLAN.md 0.3, slice 7; gap 7), and how an
offset given as ``offset=`` differs from one written in the formula.

mgcv counterparts (mgcv 1.9-4): ``discrete.mf`` (bam.r) compresses the parametric frame's columns in
``model.frame``'s order: ``interpret.gam`` (mgcv.r) puts a formula offset last in ``gp$pf``, so
``offset(x)`` comes before ``(weights)``; an ``offset=`` argument follows ``(weights)`` as ``(offset)``.
Those two columns are compressed last, so their order changes only their own rows of ``mf0``: mgcv's fits
with either form are equal. ``predict.gam`` / ``predict.bamd`` add a formula offset and ignore an
``offset=`` argument.

``make_fixtures.R`` section 69 (``bam_discrete_offset_weights``): ``deaths ~ Smoke + Pfd_NTelite_Eff +
s(age, bs="cr") + s(company, bs="re")`` with the offset ``log_exposure_adj`` in the formula (69a) or as
``offset=`` (69b), ``weights = exposure_adj``, quasipoisson, discrete fREML, ``scale = 1.25``, on section
59's frame (10^4 rows), with ``predict`` on rows 10001 to 12000; 69c a REML poisson ``gam`` with
``offset=``. Gates (docs/PRIORITIES.md): eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
from hgam.errors import HgamValidationError
from hgam.frontend.api import gam
from hgam.frontend.discrete import discrete_index

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "bam_discrete_offset_weights"
RHS = "Smoke + Pfd_NTelite_Eff + s(age, bs='cr') + s(company, bs='re')"
FORMS = {
    "formula_offset": (f"deaths ~ {RHS} + offset(log_exposure_adj)", {}),
    "argument_offset": (f"deaths ~ {RHS}", {"offset": "log_exposure_adj"}),
}


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_offset_weights", BENCH / "production_frame.py"
    )
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    n, companies, treaties = int(ref["n"]), int(ref["companies"]), int(ref["treaties"])
    data = pf.frame(n, companies, treaties)
    full = pf.frame(n + 2000, companies, treaties)
    newdata = {k: pf._rows(v, np.arange(n, n + 2000)) for k, v in full.items()}
    return ref, data, newdata


def _bam(form: str, data, scale: float):
    formula, kw = FORMS[form]
    return gam(
        formula,
        data,
        "quasipoisson",
        weights="exposure_adj",
        method="fREML",
        discrete=True,
        scale=scale,
        **kw,
    )


@pytest.fixture(scope="module")
def fits(setup):
    ref, data, _ = setup
    return {form: _bam(form, data, ref["scale_arg"]) for form in FORMS}


@pytest.mark.parametrize("form", list(FORMS))
def test_fit_meets_the_gates_against_mgcv(setup, fits, form, margin):
    ref, data, _ = setup
    r = ref[form]
    fit = fits[form]
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    np.testing.assert_array_equal(fit.prior_weights, data["exposure_adj"])
    rows = np.asarray(r["rows"]) - 1
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    # se of the linear predictor at the data rows, through predict (the offset adds no variance).
    _, se = fit.predict({k: data[k] for k in data}, se_fit=True)
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    label = f"offset with weights, bam ({form})"
    margin(label, "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(label, "se, max rel", d_se, "1% rel", FIXTURE)
    margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


@pytest.mark.parametrize("form", list(FORMS))
def test_parametric_table_meets_the_gates(setup, fits, form, margin):
    ref, _, _ = setup
    pt = ref[form]["p_table"]
    rows = fits[form].summary().parametric
    assert rows is not None
    assert [r.name for r in rows] == pt["names"]
    d_est = float(np.max(np.abs(np.array([r.estimate for r in rows]) - np.asarray(pt["estimate"]))))
    d_se = float(np.max(np.abs(np.array([r.std_error for r in rows]) / np.asarray(pt["se"]) - 1)))
    margin(f"offset with weights, p.table ({form})", "estimate, max abs", d_est, "1e-3 abs", FIXTURE)
    margin(f"offset with weights, p.table ({form})", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_est < 1e-3 and d_se < 0.01


@pytest.mark.parametrize("form", list(FORMS))
def test_predict_on_new_data_meets_the_gates(setup, fits, form, margin):
    """``predict.bamd`` adds a formula offset and ignores an ``offset=`` argument (69b's eta has none)."""
    ref, _, newdata = setup
    r = ref[form]["predict"]
    eta, se = fits[form].predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(eta) - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se) / np.asarray(r["se"]) - 1)))
    margin(f"offset with weights, predict.bamd ({form})", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(f"offset with weights, predict.bamd ({form})", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01


def test_the_two_forms_give_the_same_fit(setup, fits):
    """mgcv's 69a and 69b fits are equal (``eta_diff`` 0); hgam's too, and their predictions differ by
    the offset."""
    ref, _, newdata = setup
    assert ref["eta_diff"] == 0
    a, b = fits["formula_offset"], fits["argument_offset"]
    np.testing.assert_array_equal(np.asarray(a.eta), np.asarray(b.eta))
    np.testing.assert_allclose(
        np.asarray(a.predict(newdata)) - np.asarray(b.predict(newdata)),
        newdata["log_exposure_adj"],
        rtol=0,
        atol=1e-12,
    )


def test_the_parametric_frame_follows_model_frames_order(setup, fits):
    """``discrete.mf``'s last two compressions: ``offset(x)`` then ``(weights)``, or ``(weights)`` then
    ``(offset)`` (mgcv's ``pmf.names``, recorded in the fixture)."""
    ref, data, _ = setup
    assert ref["formula_offset"]["pmf_names"][-2:] == ["offset(log_exposure_adj)", "(weights)"]
    assert ref["argument_offset"]["pmf_names"][-2:] == ["(weights)", "(offset)"]
    y = np.asarray(data["deaths"], dtype=np.float64)
    order = {}
    for form, fit in fits.items():
        index = discrete_index(
            fit.model, fit.encode(data) | {c: data[c] for c in ("exposure_adj", "log_exposure_adj")}, y
        )
        order[form] = [c for c in index.mf0 if c in ("exposure_adj", "log_exposure_adj")]
        assert list(index.mf0)[-2:] == order[form]
    assert order == {
        "formula_offset": ["log_exposure_adj", "exposure_adj"],
        "argument_offset": ["exposure_adj", "log_exposure_adj"],
    }


def test_predict_needs_the_offset_column_only_for_a_formula_offset(setup, fits):
    _, _, newdata = setup
    without = {k: v for k, v in newdata.items() if k != "log_exposure_adj"}
    with pytest.raises(HgamValidationError, match="log_exposure_adj"):
        fits["formula_offset"].predict(without)
    np.testing.assert_array_equal(
        np.asarray(fits["argument_offset"].predict(without)),
        np.asarray(fits["argument_offset"].predict(newdata)),
    )


def test_gam_predict_ignores_an_offset_argument(setup, margin):
    """69c: ``predict.gam`` (mgcv.r) ignores ``gam``'s ``offset=`` too; the fit uses it."""
    ref, data, newdata = setup
    r = ref["gam_argument_offset"]
    fit = hgam.gam("deaths ~ s(age, bs='cr')", data, "poisson", method="REML", offset="log_exposure_adj")
    rows = np.asarray(r["rows"]) - 1
    d_fit = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    eta, se = fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(eta) - np.asarray(r["predict"]["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se) / np.asarray(r["predict"]["se"]) - 1)))
    margin("offset= argument, gam (69c)", "fit eta, max abs", d_fit, "1e-3 abs", FIXTURE)
    margin("offset= argument, predict.gam (69c)", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("offset= argument, predict.gam (69c)", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_fit < 1e-3 and d_eta < 1e-3 and d_se < 0.01
