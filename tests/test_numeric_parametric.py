"""Numeric parametric terms: a bare numeric column in the formula (docs/PLAN.md 0.3, slice 4).

mgcv counterpart: ``model.matrix`` in ``gam.setup`` (mgcv.r, mgcv 1.9-4). A numeric main effect is one
unpenalized column of the parametric block, the value itself, named by the column. R's ``terms`` keeps main
effects in the written order and puts interactions after them, so a numeric column written between factors
sits between their columns.

``make_fixtures.R`` section 63 (``numeric_parametric``) records, on section 59's production frame (10^4 rows,
10 companies, 100 treaties), a REML quasipoisson ``gam`` of ``deaths ~ Pfd_NTelite_Eff + Smoke +
Pfd_NTpref_Eff + Pfd_TBpref_Eff + s(age, bs="cr") + s(company, bs="re") + offset(log_exposure_adj)``:
the coefficient names, the parametric model matrix's first 20 rows, ``summary.gam``'s ``p.table``, the key
results, and predict on rows 10001 to 12000. Gates (docs/PRIORITIES.md): structure exact, the model matrix
1e-8 relative, eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%.

Section 64 (``numeric_parametric_discrete``, the second step) records the same formula through
``bam(discrete = TRUE)``: ``discrete.mf`` compresses each numeric column of the parametric frame alone
(``compress.df(mfp[i], m = mi)``, bam.r) and ``terms2tensor`` makes it one margin,
``model.matrix(~ x)[, -1]`` on ``mf0`` (``dt`` 1, ``qc`` 0). Held there: the compact design's structure exact,
``Xd``, ``Xbd`` and ``XWXd`` at 1e-8, the fit's key results, and ``predict.bamd`` on rows 10001 to 12000.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
import hgam.engine.discrete_ops as discrete_ops
import hgam.engine.gam_model as gam_model
import hgam.frontend.api as api
from hgam.engine.gam_model import EngineGAMFit
from hgam.engine.gam_term_build import build_python_numeric_term
from hgam.engine.gam_term_spec import TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend import bam_fit
from hgam.frontend.discrete import discretise_frame
from hgam.frontend.discrete_design import compact_design, predict_compact_design, predict_compact_ported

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


DISCRETE = "numeric_parametric_discrete"
GATE = 1e-8


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _newdata(pf, ref, p) -> dict:
    first, n = int(p["first_row"]), int(p["n"])
    full = pf.frame(first + n, int(ref["companies"]), int(ref["treaties"]))
    del full["Smoke_o"]
    rows = np.arange(first, first + n)
    return {
        k: (api.Factor(np.asarray(v.values)[rows], levels=v.levels) if isinstance(v, api.Factor) else v[rows])
        for k, v in full.items()
    }


@pytest.fixture(scope="module")
def discrete_ref():
    from conftest import FIXTURES

    with (FIXTURES / f"{DISCRETE}.json").open() as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def bam_fit_seen(setup):
    """Section 64's fit through ``hgam.bam``, with what ``fit_engine_bam`` received."""
    _, _, data = setup
    seen: dict[str, object] = {}
    original, original_compact = api.fit_engine_bam, bam_fit._compact_or_none

    def capture(model, arrays, y):
        seen.update(model=model, data=arrays, y=y)
        return original(model, arrays, y)

    def capture_compact(*args):
        seen["compact"] = original_compact(*args)
        return seen["compact"]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "fit_engine_bam", capture)
        mp.setattr(bam_fit, "_compact_or_none", capture_compact)
        fit = hgam.bam(FORMULA, data, "quasipoisson", discrete=True)
    return fit, seen


def test_compact_design_matches_mgcvs(discrete_ref, bam_fit_seen, margin, monkeypatch):
    """Section 64: the compact design's structure exact, ``Xd``, ``Xbd`` and ``XWXd`` at 1e-8."""
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)
    ref = discrete_ref
    _, seen = bam_fit_seen
    design, refusal = seen["compact"]
    assert design is not None and refusal is None  # the fit took the compact route
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    assert cd.labels == tuple(ref["term_labels"])
    assert list(cd.ts) == [t - 1 for t in ref["ts"]]
    assert list(cd.dt) == ref["dt"]
    assert list(cd.qc) == ref["qc"]
    np.testing.assert_array_equal(cd.ks, np.asarray(ref["ks"]) - 1)
    np.testing.assert_array_equal(cd.k, np.asarray(ref["kd"]) - 1)
    for ours, theirs in zip(cd.lpip, ref["lpip"], strict=True):
        np.testing.assert_array_equal(ours, np.asarray(theirs) - 1)
    worst = 0.0
    for ours, theirs in zip(cd.X, ref["Xd"], strict=True):
        theirs = np.asarray(theirs, dtype=np.float64).reshape(len(theirs), -1)
        assert ours.shape == theirs.shape
        worst = max(worst, _rel(ours, theirs))
    d_xb = _rel(cd.xb(np.asarray(ref["beta"])), ref["xb"])
    w = np.asarray(ref["w"])
    p = cd.n_coef
    xwx, _ = cd.cross_products(w, w)
    d_xwx = _rel(xwx, np.asarray(ref["xwx"], dtype=np.float64).reshape(p, p))
    margin("numeric parametric, compact", "Xd, max rel over marginals", worst, "1e-8 rel", DISCRETE)
    margin("numeric parametric, compact", "Xbd, max rel", d_xb, "1e-8 rel", DISCRETE)
    margin("numeric parametric, compact", "X'WX vs XWXd, max rel", d_xwx, "1e-8 rel", DISCRETE)
    assert worst < GATE and d_xb < GATE and d_xwx < GATE


def test_bam_meets_the_gates_against_mgcv(setup, discrete_ref, bam_fit_seen, margin):
    """Section 64: the discrete fit's structure, eta, se and per-term edf."""
    _, _, data = setup
    r = discrete_ref["bam"]
    fit, _ = bam_fit_seen
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    assert fit.log_lambda.size == r["n_sp"]
    rows = np.asarray(r["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    margin("numeric parametric, bam", "eta, max abs", d_eta, "1e-3 abs", DISCRETE)
    margin("numeric parametric, bam", "se, max rel", d_se, "1% rel", DISCRETE)
    margin("numeric parametric, bam", "edf, fraction of gate", d_edf, "0.05 abs or 1%", DISCRETE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_discrete_predict_takes_the_compact_route_and_meets_the_gates(
    setup, discrete_ref, bam_fit_seen, margin
):
    """Section 64: ``predict.bamd`` on 2000 new rows, with no n x p design formed."""
    ref, pf, _ = setup
    p = discrete_ref["predict"]
    fit, _ = bam_fit_seen
    assert predict_compact_ported(fit.model)
    newdata = _newdata(pf, ref, p)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gam_model, "predict_design", lambda *a, **k: pytest.fail("dense design formed"))
        eta, se = fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(eta - np.asarray(p["eta"]))))
    d_se = float(np.max(np.abs(se / np.asarray(p["se"]) - 1)))
    margin("numeric parametric, predict.bamd", "eta, max abs", d_eta, "1e-3 abs", DISCRETE)
    margin("numeric parametric, predict.bamd", "se, max rel", d_se, "1% rel", DISCRETE)
    assert d_eta < 1e-3 and d_se < 0.01

    # the compact route against hgam's dense route at the same binned rows: a check between two hgam routes
    data = discretise_frame(fit.model, fit.encode(newdata))
    eta0, se0 = EngineGAMFit.predict(fit, data, "link", se_fit=True)
    offset = np.asarray(newdata["log_exposure_adj"], dtype=np.float64)
    assert float(np.max(np.abs(eta - eta0))) < 1e-12 * max(1.0, float(np.max(np.abs(eta0 - offset))))
    np.testing.assert_allclose(se, se0, rtol=1e-11)
    design = predict_compact_design(fit.model, fit.term_states, fit.encode(newdata))
    assert design.labels[1] == "Pfd_NTelite_Eff" and design.dt[1] == 1


def test_discrete_bam_refuses_a_numeric_term_that_is_also_a_smooth_covariate(setup):
    """``x + s(x)`` in a discrete fit: mgcv reuses the smooth's compression; not held to a fixture yet."""
    _, _, data = setup
    with pytest.raises(HgamNotImplementedError, match="'age' is also a smooth's covariate"):
        hgam.bam("deaths ~ Smoke + age + s(age, bs='cr')", data, "quasipoisson", discrete=True)
