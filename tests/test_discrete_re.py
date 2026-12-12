"""``re`` terms in ``bam(discrete = TRUE)``'s compact design (docs/PLAN.md 0.3, slice 2, first step).

mgcv counterpart: the ``if (discretize)`` block of ``bam`` (bam.r, mgcv 1.9-4), "not a tensor smooth" branch,
over ``smooth.construct.re.smooth.spec`` (smooth.r). A one-variable ``re`` has ``dim`` 1, so bam's
``tensor.possible`` marking leaves it a plain smooth: its marginal is ``G$X[1:nr, first.para:last.para]``, the
indicator of the factor's levels in ``discrete.mf``'s order, with ``qc = 0`` and no ``v``.

``make_fixtures.R`` section 59 records ``bam(..., fit = FALSE)``'s compact design of ``deaths ~ Smoke + s(age,
bs="cr") + s(company, bs="re") + s(company_treaty, bs="re") + offset(log_exposure_adj)`` on section 58's
production frame (10^4 rows, 10 companies, 100 treaties), ``Xbd`` at the fit's coefficients, ``XWXd`` /
``XWyd`` at its final working weights and response, and the fit's key results. Gates: the integer structure
exact, ``Xd`` and the products 1e-8 relative (as sections 52 and 53); hgam's products on its own design equal
to its dense rows multiplied out at 1e-12; the fit at ``docs/PRIORITIES.md``'s gates (eta 1e-3 absolute, se
1%, per-term edf 0.05 or 1%).
"""

import dataclasses
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
import hgam.engine.discrete_ops as discrete_ops
import hgam.engine.gam_model as gam_model
import hgam.frontend.api as api
from hgam.engine.discrete_ops import xwxd, xwyd
from hgam.engine.gam_model import EngineGAMFit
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
FIXTURE = "bam_discrete_two_re"
FORMULA = (
    "deaths ~ Smoke + s(age, bs='cr') + s(company, bs='re') + s(company_treaty, bs='re')"
    " + offset(log_exposure_adj)"
)
GATE = 1e-8


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.fixture(scope="module")
def two_re(load_fixture_module):
    """The section 59 fit through ``hgam.bam``, with what ``fit_engine_bam`` received."""
    ref = load_fixture_module(FIXTURE)
    spec = importlib.util.spec_from_file_location("bench_production_frame", BENCH / "production_frame.py")
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    del data["Smoke_o"]  # an ordered factor; not used here, and hgam refuses it on sight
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
    seen["pf"] = pf
    return ref, data, fit, seen


@pytest.fixture(scope="module")
def load_fixture_module():
    import json

    from conftest import FIXTURES

    def _load(name: str) -> dict:
        with (FIXTURES / f"{name}.json").open() as fh:
            return json.load(fh)

    return _load


def test_compact_design_matches_mgcvs_with_two_re_terms(two_re, margin):
    ref, _, fit, seen = two_re
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    assert cd.labels == tuple(ref["term_labels"])
    assert list(cd.ts) == [t - 1 for t in ref["ts"]]
    assert list(cd.dt) == ref["dt"]
    assert list(cd.qc) == ref["qc"] == [0] * len(ref["qc"])
    np.testing.assert_array_equal(cd.ks, np.asarray(ref["ks"]) - 1)
    np.testing.assert_array_equal(cd.k, np.asarray(ref["kd"]) - 1)
    for ours, theirs in zip(cd.lpip, ref["lpip"], strict=True):
        np.testing.assert_array_equal(ours, np.asarray(theirs) - 1)
    assert all(v.size == 0 for v in cd.v)
    assert len(cd.X) == len(ref["Xd"])
    worst = 0.0
    for ours, theirs in zip(cd.X, ref["Xd"], strict=True):
        theirs = np.asarray(theirs, dtype=np.float64).reshape(len(theirs), -1)
        assert ours.shape == theirs.shape
        worst = max(worst, _rel(ours, theirs))
    margin("compact design, re", "Xd, max rel over marginals", worst, "1e-8 rel", FIXTURE)
    assert worst < GATE

    d_xb = _rel(cd.xb(np.asarray(ref["beta"])), ref["xb"])
    margin("compact design, re", "xbd(hgam design, mgcv coef) vs Xbd", d_xb, "1e-8 rel", FIXTURE)
    assert d_xb < GATE


def test_cross_products_match_xwxd_and_the_dense_design(two_re, margin, monkeypatch):
    # Without the Numba kernel (the test-fast job has it), so the indexed path is the one held to XWXd.
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)
    ref, _, _, seen = two_re
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    w, z = np.asarray(ref["w"]), np.asarray(ref["z"])
    xwx, xwy = cd.cross_products(w, w * z)
    p = cd.n_coef
    ref_xwx = np.asarray(ref["xwx"], dtype=np.float64).reshape(p, p)
    d_xwx, d_xwy = _rel(xwx, ref_xwx), _rel(xwy.ravel(), ref["xwy"])
    margin("compact design, re", "X'WX vs XWXd, max rel", d_xwx, "1e-8 rel", FIXTURE)
    margin("compact design, re", "X'Wz vs XWyd, max rel", d_xwy, "1e-8 rel", FIXTURE)
    assert d_xwx < GATE and d_xwy < GATE

    # mgcv's XWXd / XWyd path, ported (hgam.engine.discrete_ops), on hgam's design
    args = (cd.X, w, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc)
    assert _rel(xwxd(*args), ref_xwx) < GATE
    assert _rel(np.ravel(xwyd(cd.X, w, z, cd.k, cd.ks, cd.ts, cd.dt, cd.v, cd.qc)), ref["xwy"]) < GATE

    # the dense rows of the same design, multiplied out, give the same products
    dense = cd.dense_rows(0, cd.k.shape[0])
    np.testing.assert_allclose(
        xwx, dense.T @ (w[:, None] * dense), rtol=0, atol=1e-12 * np.abs(ref_xwx).max()
    )


def test_the_fit_takes_the_compact_route(two_re):
    _, _, _, seen = two_re
    design, refusal = seen["compact"]
    assert design is not None and refusal is None


def test_the_fit_meets_the_gates_against_mgcv(two_re, margin):
    ref, data, fit, _ = two_re
    r = ref["fit"]
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"] == r["rank"]
    rows = np.asarray(r["rows"]) - 1
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    edf = r["edf"]
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in edf.items())
    margin("re discrete fit", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("re discrete fit", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3
    assert d_edf <= 1.0


def test_re_blocks_are_indexed(two_re):
    _, _, _, seen = two_re
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    assert [cd.labels[i] for i in cd.indexed] == ["s(company)", "s(company_treaty)"]


@pytest.mark.parametrize("block_rows", [None, 777])
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("index_dtype", [np.int32, np.intp])
def test_indexed_products_are_the_dense_rows_products(two_re, block_rows, reduced, index_dtype, monkeypatch):
    """The indexed accumulation (0.3 slice 2, second step) against the same design's chunked dense rows, at
    1e-12 of the largest entry: every block pair, with ``drop`` (a column of each kind removed), over
    several blocks of rows and on the distinct-row reduction, with ``k`` in either index type
    ``stack_index`` gives (the sparse scatter takes the index as its CSC row indices)."""
    monkeypatch.setattr(discrete_ops, "_KERNEL", None)  # the Numba kernel would shadow both paths
    ref, _, _, seen = two_re
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    k = cd.k.astype(index_dtype)
    k.flags.writeable = False
    drop = np.array([2, int(cd.lpip[cd.indexed[0]][3]), int(cd.lpip[cd.indexed[1]][0])])
    cd = dataclasses.replace(cd, k=k, drop=drop, rows=distinct_rows(k, cd.ks) if reduced else None)
    assert cd.k.dtype == index_dtype
    w, z = np.asarray(ref["w"]), np.asarray(ref["z"])
    xwx, xwy = cd.cross_products(w, w * z, block_rows=block_rows)
    chunked = dataclasses.replace(cd, indexed=())
    xwx_c, xwy_c = chunked.cross_products(w, w * z, block_rows=block_rows)
    assert xwx.shape == (cd.width, cd.width)
    np.testing.assert_allclose(xwx, xwx_c, rtol=0, atol=1e-12 * np.abs(xwx_c).max())
    np.testing.assert_allclose(xwy, xwy_c, rtol=0, atol=1e-12 * np.abs(xwy_c).max())


def test_an_indexed_block_must_be_one_unconstrained_marginal(two_re):
    _, _, _, seen = two_re
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    with pytest.raises(HgamValidationError, match="indexed block"):
        dataclasses.replace(cd, indexed=(len(cd.ts),))


PREDICT = "bam_discrete_two_re_predict"


@pytest.fixture(scope="module")
def two_re_newdata(two_re, load_fixture_module):
    """Section 60: rows ``first_row`` to ``first_row + n - 1`` of the same production frame, and mgcv's
    ``predict(b59, newdata, se.fit = TRUE)`` there."""
    ref = load_fixture_module(PREDICT)
    pf = two_re[3]["pf"]
    first, n = int(ref["first_row"]), int(ref["n"])
    full = pf.frame(first + n, int(ref["companies"]), int(ref["treaties"]))
    del full["Smoke_o"]
    rows = np.arange(first, first + n)
    newdata = {
        k: (api.Factor(np.asarray(v.values)[rows], levels=v.levels) if isinstance(v, api.Factor) else v[rows])
        for k, v in full.items()
    }
    return ref, newdata


def test_predict_on_new_data_takes_the_compact_route_and_meets_the_gates(two_re, two_re_newdata, margin):
    """``predict.bamd`` with ``re`` (0.3 slice 2, third step): eta and se against mgcv at the gates (1e-3
    absolute, 1% relative), with no n x p matrix formed."""
    _, _, fit, _ = two_re
    ref, newdata = two_re_newdata
    assert predict_compact_ported(fit.model)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gam_model, "predict_design", lambda *a, **k: pytest.fail("dense design formed"))
        eta, se = fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(eta - np.asarray(ref["eta"]))))
    d_se = float(np.max(np.abs(se / np.asarray(ref["se"]) - 1)))
    margin("re predict.bamd", "eta, max abs", d_eta, "1e-3 abs", PREDICT)
    margin("re predict.bamd", "se, max rel", d_se, "1% rel", PREDICT)
    assert d_eta < 1e-3
    assert d_se < 0.01


def test_predict_compact_route_is_the_dense_route(two_re, two_re_newdata):
    """The compact route against hgam's dense route at the same binned rows: a check between two hgam
    routes, not parity evidence."""
    _, _, fit, _ = two_re
    _, newdata = two_re_newdata
    eta, se = fit.predict(newdata, se_fit=True)
    data = discretise_frame(fit.model, fit.encode(newdata))
    eta0, se0 = EngineGAMFit.predict(fit, data, "link", se_fit=True)
    offset = np.asarray(newdata["log_exposure_adj"], dtype=np.float64)
    assert float(np.max(np.abs(eta - eta0))) < 1e-12 * max(1.0, float(np.max(np.abs(eta0 - offset))))
    np.testing.assert_allclose(se, se0, rtol=1e-11)
    design = predict_compact_design(fit.model, fit.term_states, fit.encode(newdata))
    assert [design.labels[i] for i in design.indexed] == ["s(company)", "s(company_treaty)"]


def test_predict_refuses_an_unseen_re_level(two_re, two_re_newdata):
    _, _, fit, _ = two_re
    _, newdata = two_re_newdata
    data = fit.encode(newdata)
    data["company"] = data["company"].copy()
    data["company"][0] = 10
    with pytest.raises(HgamNotImplementedError, match="unseen level"):
        fit.predict(data, encoded=True)
