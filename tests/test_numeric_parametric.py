"""Numeric parametric terms: a bare numeric column in the formula (docs/PLAN.md 0.3, slice 4, first step).

mgcv counterpart: ``model.matrix`` in ``gam.setup`` (mgcv.r, mgcv 1.9-4). A numeric main effect is one
unpenalized column of the parametric block, the value itself, named by the column. R's ``terms`` keeps main
effects in the written order and puts interactions after them, so a numeric column written between factors
sits between their columns.

``make_fixtures.R`` section 63 (``numeric_parametric``) records, on section 59's production frame (10^4 rows,
10 companies, 100 treaties), a REML quasipoisson ``gam`` of ``deaths ~ Pfd_NTelite_Eff + Smoke +
Pfd_NTpref_Eff + Pfd_TBpref_Eff + s(age, bs="cr") + s(company, bs="re") + offset(log_exposure_adj)``:
the coefficient names, the parametric model matrix's first 20 rows, ``summary.gam``'s ``p.table``, the key
results, and predict on rows 10001 to 12000. Gates (docs/PRIORITIES.md): structure exact, the model matrix
1e-8 relative, eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%. The discrete design (bam.r's
``terms2tensor``) is the second step; until then ``bam(discrete=True)`` refuses the term by name.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
import hgam.frontend.api as api
from hgam.engine.gam_term_build import build_python_numeric_term
from hgam.engine.gam_term_spec import TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "numeric_parametric"
FORMULA = (
    "deaths ~ Pfd_NTelite_Eff + Smoke + Pfd_NTpref_Eff + Pfd_TBpref_Eff + s(age, bs='cr')"
    " + s(company, bs='re') + offset(log_exposure_adj)"
)


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_numeric", BENCH / "production_frame.py"
    )
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    del data["Smoke_o"]  # an ordered factor; not used here, and hgam refuses it on sight
    return ref, pf, data


@pytest.fixture(scope="module")
def gam_fit(setup):
    _, _, data = setup
    return hgam.gam(FORMULA, data, "quasipoisson", method="REML")


def test_parametric_block_structure_and_model_matrix(setup, gam_fit, margin):
    """The coefficient names in mgcv's order, and the parametric model matrix's first 20 rows at 1e-8."""
    ref, _, data = setup
    fit = gam_fit
    assert list(fit.parametric_names) == ref["names"]
    assert fit.n_parametric == len(ref["names"]) == 5
    x_ref = np.asarray(ref["X_para"], dtype=np.float64)
    x = np.asarray(fit.design["x"], dtype=np.float64)[:20, :5]
    d_x = float(np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)))
    margin("numeric parametric", "model matrix, max rel", d_x, "1e-8 rel", FIXTURE)
    assert d_x < 1e-8
    np.testing.assert_array_equal(x[:, 1], np.asarray(data["Pfd_NTelite_Eff"])[:20])


def test_gam_meets_the_gates_against_mgcv(setup, gam_fit, margin):
    """The REML gam's structure, eta, se and per-term edf (the numeric terms' edf is 1 each)."""
    ref, _, data = setup
    r = ref["gam"]
    fit = gam_fit
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    assert fit.log_lambda.size == r["n_sp"]
    rows = np.asarray(r["rows"]) - 1
    eta, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    margin("numeric parametric, gam", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("numeric parametric, gam", "se, max rel", d_se, "1% rel", FIXTURE)
    margin("numeric parametric, gam", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_parametric_estimates_and_standard_errors(setup, gam_fit, margin):
    """``summary.gam``'s ``p.table`` estimates and standard errors (``sqrt(diag(Vp))[1:nsdf]``). Not a gate of
    their own: reported, and held to the eta and se gates' sizes."""
    ref, _, _ = setup
    fit = gam_fit
    p = ref["p_table"]
    est = np.asarray(fit.coef_full[:5], dtype=np.float64)
    se = np.sqrt(np.diag(fit.vcov())[:5])
    d_est = float(np.max(np.abs(est - np.asarray(p["estimate"]))))
    d_se = float(np.max(np.abs(se / np.asarray(p["se"]) - 1)))
    margin("numeric parametric, gam", "p.table estimate, max abs", d_est, "1e-3 abs", FIXTURE)
    margin("numeric parametric, gam", "p.table se, max rel", d_se, "1% rel", FIXTURE)
    assert d_est < 1e-3 and d_se < 0.01


def test_gam_predict_on_new_data(setup, gam_fit, margin):
    """Predict on rows 10001 to 12000: the numeric columns are newdata's values."""
    ref, pf, _ = setup
    p = ref["predict"]
    first, n = int(p["first_row"]), int(p["n"])
    full = pf.frame(first + n, int(ref["companies"]), int(ref["treaties"]))
    del full["Smoke_o"]
    rows = np.arange(first, first + n)
    newdata = {
        k: (api.Factor(np.asarray(v.values)[rows], levels=v.levels) if isinstance(v, api.Factor) else v[rows])
        for k, v in full.items()
    }
    eta, se = gam_fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(eta - np.asarray(p["eta"]))))
    d_se = float(np.max(np.abs(se / np.asarray(p["se"]) - 1)))
    margin("numeric parametric, gam predict", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("numeric parametric, gam predict", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01


def test_numeric_term_is_the_column_itself():
    term = TermSpec(label="x", variables=("x",), basis="numeric")
    x = np.array([0.5, -2.0, 3.25])
    extract = build_python_numeric_term(x, term)
    np.testing.assert_array_equal(extract.design, x[:, None])
    assert extract.s == () and extract.rank == ()
    with pytest.raises(HgamValidationError, match="exactly one column"):
        TermSpec(label="x:z", variables=("x", "z"), basis="numeric")
    with pytest.raises(HgamValidationError, match="must not carry k"):
        TermSpec(label="x", variables=("x",), basis="numeric", k=(5,))


def test_terms_of_one_degree_keep_the_written_order_and_interactions_follow(load_fixture, margin):
    """Section 63b: R's ``terms`` puts main effects in written order (numeric or factor), then interactions,
    whatever the written order. ``y ~ A + A:B + x + B``: names and model matrix exact, eta at its gate."""
    ref = load_fixture("numeric_parametric_order")
    data = {k: np.asarray(v) for k, v in ref["data"].items()}
    fit = hgam.gam("y ~ A + A:B + x + B + s(z, bs='cr', k=5)", data, "poisson", method="REML")
    assert list(fit.parametric_names) == ref["names"]
    x_ref = np.asarray(ref["X_para"], dtype=np.float64)
    x = np.asarray(fit.design["x"], dtype=np.float64)[:, : x_ref.shape[1]]
    d_x = float(np.max(np.abs(x - x_ref)) / np.max(np.abs(x_ref)))
    d_eta = float(np.max(np.abs(np.asarray(fit.eta) - np.asarray(ref["eta"]))))
    margin("numeric parametric order", "model matrix, max rel", d_x, "1e-8 rel", "numeric_parametric_order")
    margin("numeric parametric order", "eta, max abs", d_eta, "1e-3 abs", "numeric_parametric_order")
    assert d_x < 1e-8 and d_eta < 1e-3


def test_a_numeric_column_in_an_interaction_is_refused(setup):
    _, _, data = setup
    with pytest.raises(HgamNotImplementedError, match="interaction 'Smoke:Pfd_NTelite_Eff' names a numeric"):
        hgam.gam(
            "deaths ~ Smoke + Pfd_NTelite_Eff + Smoke:Pfd_NTelite_Eff + s(age, bs='cr')",
            data,
            "quasipoisson",
            method="REML",
        )


def test_discrete_bam_refuses_the_numeric_term_by_name(setup):
    """The compact design's numeric margin is the second step of slice 4."""
    _, _, data = setup
    with pytest.raises(
        HgamNotImplementedError, match="numeric parametric term 'Pfd_NTelite_Eff' is not discretised"
    ):
        hgam.bam("deaths ~ Smoke + Pfd_NTelite_Eff + s(age, bs='cr')", data, "quasipoisson", discrete=True)
