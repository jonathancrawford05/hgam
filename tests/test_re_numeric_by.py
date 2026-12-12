"""A numeric ``by`` on ``re``: ``s(company, bs="re", by=prefWO)`` (docs/PLAN.md 0.3, slice 3, first step).

mgcv counterpart: ``smoothCon``'s numeric-by branch (smooth.r, mgcv 1.9-4) over
``smooth.construct.re.smooth.spec``: the level indicator's rows times the by values, labelled
``s(company):prefWO``, no constraint (a re has none) and the penalty unchanged. In ``bam(discrete = TRUE)``
(bam.r's ``if (discretize)`` block, ``apply.by = FALSE``) the by column is the block's first marginal and the
unscaled indicator its second (``dt = 2``).

``make_fixtures.R`` section 61 (``re_numeric_by``) records, on section 59's production frame (10^4 rows, 10
companies, 100 treaties): 61a ``smoothCon``'s ``X``, ``S`` and ``C``; 61b a REML ``gam`` of ``deaths ~ Smoke +
s(age, bs="cr") + s(company, bs="re") + s(company, bs="re", by=prefWO) + offset(log_exposure_adj)`` and its
predict on rows 10001 to 12000; 61c the same formula's ``bam(discrete = TRUE)`` compact design, ``Xbd``,
``XWXd`` / ``XWyd`` at the fit's weights, and the fit. Section 62 (``re_numeric_by_predict``) records
``predict.bamd`` of the 61c fit on rows 10001 to 12000 (0.3 slice 3, second step). Gates (docs/PRIORITIES.md):
structure exact, basis, penalty and the compact design's products 1e-8 relative, eta 1e-3 absolute, se 1%
relative, per-term edf 0.05 or 1%.
"""

import dataclasses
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
from hgam.engine.gam_term_build import build_python_re_term
from hgam.engine.gam_term_spec import TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend import bam_fit
from hgam.frontend.discrete import discretise_frame
from hgam.frontend.discrete_design import (
    compact_design,
    distinct_rows,
    predict_compact_design,
    predict_compact_ported,
)

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "re_numeric_by"
FORMULA = (
    "deaths ~ Smoke + s(age, bs='cr') + s(company, bs='re') + s(company, bs='re', by=prefWO)"
    " + offset(log_exposure_adj)"
)
GATE = 1e-8


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location("bench_production_frame_by", BENCH / "production_frame.py")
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


@pytest.fixture(scope="module")
def bam_fit_seen(setup):
    """The section 61c fit through ``hgam.bam``, with what ``fit_engine_bam`` received."""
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


def _newdata(pf, ref, p) -> dict:
    """Rows ``first_row`` to ``first_row + n - 1`` of the same production frame."""
    first, n = int(p["first_row"]), int(p["n"])
    full = pf.frame(first + n, int(ref["companies"]), int(ref["treaties"]))
    del full["Smoke_o"]
    rows = np.arange(first, first + n)
    return {
        k: (api.Factor(np.asarray(v.values)[rows], levels=v.levels) if isinstance(v, api.Factor) else v[rows])
        for k, v in full.items()
    }


def _key_results(fit, data, r, rows):
    eta, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    return d_eta, d_se, d_edf


def test_smoothcon_design_and_penalty(setup, margin):
    """61a: the by-scaled indicator and the unchanged identity penalty, at 1e-8."""
    ref, _, data = setup
    n_levels = len(data["company"].levels)
    term = TermSpec(
        label="s(company):prefWO", variables=("company",), basis="re", n_levels=n_levels, by="prefWO"
    )
    lookup = {lv: i for i, lv in enumerate(data["company"].levels)}
    codes = np.array([lookup[v] for v in data["company"].values], dtype=np.int64)
    extract = build_python_re_term(codes, n_levels, term, by=np.asarray(data["prefWO"], dtype=np.float64))
    assert ref["label"] == term.label and ref["C_rows"] == 0
    x_ref = np.asarray(ref["X"], dtype=np.float64)
    assert extract.design.shape == x_ref.shape
    d_x = float(np.max(np.abs(extract.design - x_ref)))
    d_s = float(np.max(np.abs(extract.s[0] - np.asarray(ref["S"], dtype=np.float64))))
    margin("re with numeric by", "smoothCon X, max abs", d_x, "1e-8 rel", FIXTURE)
    assert d_x < GATE and d_s < GATE
    with pytest.raises(HgamValidationError, match="by values exactly"):
        build_python_re_term(codes, n_levels, term)


def test_gam_meets_the_gates_against_mgcv(setup, gam_fit, margin):
    """61b: the REML gam's structure, eta, se and per-term edf."""
    ref, _, data = setup
    r = ref["gam"]
    fit = gam_fit
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    assert fit.log_lambda.size == r["n_sp"]
    d_eta, d_se, d_edf = _key_results(fit, data, r, np.asarray(r["rows"]) - 1)
    margin("re with numeric by, gam", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("re with numeric by, gam", "se, max rel", d_se, "1% rel", FIXTURE)
    margin("re with numeric by, gam", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_gam_predict_on_new_data(setup, gam_fit, margin):
    """61b: predict on rows 10001 to 12000 (``PredictMat`` scales the indicator rows by newdata's by)."""
    ref, pf, _ = setup
    p = ref["predict"]
    newdata = _newdata(pf, ref, p)
    eta, se = gam_fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(eta - np.asarray(p["eta"]))))
    d_se = float(np.max(np.abs(se / np.asarray(p["se"]) - 1)))
    margin("re with numeric by, gam predict", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("re with numeric by, gam predict", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01


def test_compact_design_matches_mgcvs(setup, bam_fit_seen, margin, monkeypatch):
    """61c: the compact design's structure exact, ``Xd``, ``Xbd``, ``XWXd`` and ``XWyd`` at 1e-8."""
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)
    ref, _, _ = setup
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
    # the by block (two marginals) is indexed too, since 0.3 slice 9's fifth step
    assert [cd.labels[i] for i in cd.indexed] == ["s(company)", "s(company):prefWO"]
    worst = 0.0
    for ours, theirs in zip(cd.X, ref["Xd"], strict=True):
        theirs = np.asarray(theirs, dtype=np.float64).reshape(len(theirs), -1)
        assert ours.shape == theirs.shape
        worst = max(worst, _rel(ours, theirs))
    d_xb = _rel(cd.xb(np.asarray(ref["beta"])), ref["xb"])
    w = np.asarray(ref["w"])
    p = cd.n_coef
    ref_xwx = np.asarray(ref["xwx"], dtype=np.float64).reshape(p, p)
    xwx, _ = cd.cross_products(w, w)
    d_xwx = _rel(xwx, ref_xwx)
    margin("re with numeric by, compact", "Xd, max rel over marginals", worst, "1e-8 rel", FIXTURE)
    margin("re with numeric by, compact", "Xbd, max rel", d_xb, "1e-8 rel", FIXTURE)
    margin("re with numeric by, compact", "X'WX vs XWXd, max rel", d_xwx, "1e-8 rel", FIXTURE)
    assert worst < GATE and d_xb < GATE and d_xwx < GATE


@pytest.mark.parametrize("block_rows", [None, 777])
@pytest.mark.parametrize("reduced", [False, True])
def test_indexed_by_products_are_the_dense_rows_products(
    setup, bam_fit_seen, block_rows, reduced, monkeypatch
):
    """The by block in the indexed accumulation (0.3 slice 9, fifth step) against the same design's chunked
    dense rows, at 1e-12 of the largest entry: every block pair, with ``drop`` (a column of the plain ``re``
    and of the by block removed), over several blocks of rows and on the distinct-row reduction. A check
    between two hgam routes; section 61c's ``XWXd`` holds the indexed route to mgcv above."""
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)  # the Numba kernel would shadow both paths
    ref, _, _ = setup
    _, seen = bam_fit_seen
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    j_re, j_by = cd.indexed
    drop = np.array([2, int(cd.lpip[j_re][3]), int(cd.lpip[j_by][1])])
    cd = dataclasses.replace(cd, drop=drop, rows=distinct_rows(cd.k, cd.ks) if reduced else None)
    w = np.asarray(ref["w"])
    z = np.linspace(-1.0, 2.0, w.size)
    xwx, xwy = cd.cross_products(w, w * z, block_rows=block_rows)
    chunked = dataclasses.replace(cd, indexed=())
    xwx_c, xwy_c = chunked.cross_products(w, w * z, block_rows=block_rows)
    assert xwx.shape == (cd.width, cd.width)
    np.testing.assert_allclose(xwx, xwx_c, rtol=0, atol=1e-12 * np.abs(xwx_c).max())
    np.testing.assert_allclose(xwy, xwy_c, rtol=0, atol=1e-12 * np.abs(xwy_c).max())


def test_an_indexed_two_marginal_block_needs_a_one_column_by(setup, bam_fit_seen):
    """A ``dt`` 2 block is indexed only when its first marginal is one column (the by)."""
    _, seen = bam_fit_seen
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    j_by = cd.indexed[1]
    widened = list(cd.X)
    widened[cd.ts[j_by]] = np.hstack([widened[cd.ts[j_by]]] * 2)
    with pytest.raises(HgamValidationError, match="indexed block"):
        dataclasses.replace(cd, X=tuple(widened))


def test_bam_meets_the_gates_against_mgcv(setup, bam_fit_seen, margin):
    """61c: the discrete fit's structure, eta, se and per-term edf."""
    ref, _, data = setup
    r = ref["bam"]
    fit, _ = bam_fit_seen
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    assert fit.log_lambda.size == r["n_sp"]
    d_eta, d_se, d_edf = _key_results(fit, data, r, np.asarray(r["rows"]) - 1)
    margin("re with numeric by, bam", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("re with numeric by, bam", "se, max rel", d_se, "1% rel", FIXTURE)
    margin("re with numeric by, bam", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_a_factor_by_on_re_is_refused(setup):
    _, _, data = setup
    with pytest.raises(HgamNotImplementedError, match="factor by= on a random-effect smooth"):
        hgam.gam(
            "deaths ~ s(age, bs='cr') + s(company, bs='re', by=Smoke)", data, "quasipoisson", method="REML"
        )


PREDICT = "re_numeric_by_predict"


def test_discrete_predict_takes_the_compact_route_and_meets_the_gates(setup, bam_fit_seen, margin):
    """Section 62: ``predict.bamd`` of the 61c fit on 2000 new rows (0.3 slice 3, second step), with no n x p
    design formed."""
    from conftest import FIXTURES

    ref, pf, _ = setup
    with (FIXTURES / f"{PREDICT}.json").open() as fh:
        p = json.load(fh)
    fit, _ = bam_fit_seen
    assert predict_compact_ported(fit.model)
    newdata = _newdata(pf, ref, p)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gam_model, "predict_design", lambda *a, **k: pytest.fail("dense design formed"))
        eta, se = fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(eta - np.asarray(p["eta"]))))
    d_se = float(np.max(np.abs(se / np.asarray(p["se"]) - 1)))
    margin("re with numeric by, predict.bamd", "eta, max abs", d_eta, "1e-3 abs", PREDICT)
    margin("re with numeric by, predict.bamd", "se, max rel", d_se, "1% rel", PREDICT)
    assert d_eta < 1e-3 and d_se < 0.01

    # the compact route against hgam's dense route at the same binned rows: a check between two hgam routes
    data = discretise_frame(fit.model, fit.encode(newdata))
    eta0, se0 = EngineGAMFit.predict(fit, data, "link", se_fit=True)
    offset = np.asarray(newdata["log_exposure_adj"], dtype=np.float64)
    assert float(np.max(np.abs(eta - eta0))) < 1e-12 * max(1.0, float(np.max(np.abs(eta0 - offset))))
    np.testing.assert_allclose(se, se0, rtol=1e-11)
    design = predict_compact_design(fit.model, fit.term_states, fit.encode(newdata))
    assert [design.labels[i] for i in design.indexed] == ["s(company)", "s(company):prefWO"]
    assert list(design.dt)[-1] == 2  # the by block: the by column, then the indicator
