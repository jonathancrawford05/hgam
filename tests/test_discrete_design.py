"""hgam's own compact design for a discrete fit, held to ``bam(..., discrete = TRUE, fit = FALSE)``'s.

``make_fixtures.R`` section 52a records the exit fit's ``Xd``, ``kd``, ``ks``, ``ts``, ``dt``, ``v``, ``qc``
and ``lpip``. :func:`~hgam.frontend.discrete_design.compact_design` builds them from the model and data
alone (the bases on ``discrete.mf``'s padded frame, mgcv's row order). Gates: deterministic pieces, the
integer structure exact and ``Xd`` at 1e-8 relative; ``xbd`` on the result equals hgam's fitted eta at 1e-8.

Section 52b (te, factor-by s and te) is not held here: hgam's compact design refuses those terms, and 52b's
data come from R's ``runif`` and ``rnorm``, which the fixture does not record."""

import dataclasses
import json

import numpy as np
import pytest
from conftest import FIXTURES
from test_discrete_ops import HGAM_FORMULA

import hgam
import hgam.frontend.api as api
from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import Factor
from hgam.frontend.discrete_design import compact_design

GATE = 1e-8


def _load(name: str) -> dict:
    with (FIXTURES / f"{name}.json").open() as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def exit_fit():
    """The exit fit through ``hgam.bam``, with the model, data and response ``fit_engine_bam`` received."""
    ref, rows = _load("xbd_exit_formula"), _load("bam_discrete_exit_formula")
    data: dict[str, object] = {}
    for name in rows["data"][0]:
        if name == "p":
            continue
        values = [r[name] for r in rows["data"]]
        data[name] = (
            Factor(values, ref["levels"][name]) if name in ref["levels"] else np.asarray(values, float)
        )
    seen: dict[str, object] = {}
    original = api.fit_engine_bam

    def capture(model, arrays, y):
        seen.update(model=model, data=arrays, y=y)
        return original(model, arrays, y)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "fit_engine_bam", capture)
        fit = hgam.bam(
            HGAM_FORMULA,
            data=data,
            family="binomial",
            link="cloglog",
            weights="ExposCnt",
            knots=rows["knots"],
            discrete=True,
            select=True,
        )
    return fit, seen


def test_compact_design_matches_mgcvs_on_the_exit_fit(exit_fit, load_fixture, margin):
    fit, seen = exit_fit
    ref = load_fixture("xbd_exit_formula")
    cd = compact_design(seen["model"], seen["data"], seen["y"])

    assert cd.labels == tuple(ref["term_labels"])
    assert list(cd.ts) == [t - 1 for t in ref["ts"]]
    assert list(cd.dt) == ref["dt"]
    assert list(cd.qc) == ref["qc"]
    np.testing.assert_array_equal(cd.ks, np.asarray(ref["ks"]) - 1)
    np.testing.assert_array_equal(cd.k, np.asarray(ref["kd"]) - 1)
    assert len(cd.lpip) == len(ref["lpip"])
    for ours, theirs in zip(cd.lpip, ref["lpip"], strict=True):
        np.testing.assert_array_equal(ours, np.asarray(theirs) - 1)
    for ours, theirs in zip(cd.v, ref["v"], strict=True):
        np.testing.assert_array_equal(ours, np.asarray(theirs, dtype=np.float64))
    assert cd.drop is None

    assert len(cd.X) == len(ref["Xd"])
    worst = 0.0
    for ours, theirs in zip(cd.X, ref["Xd"], strict=True):
        theirs = np.asarray(theirs, dtype=np.float64).reshape(len(theirs), -1)
        assert ours.shape == theirs.shape
        worst = max(worst, float(np.max(np.abs(ours - theirs)) / np.max(np.abs(theirs))))
    margin("compact design", "Xd, max rel over marginals", worst, "1e-8 rel", "xbd_exit_formula")
    assert worst < GATE

    # The product on hgam's own compact design is hgam's fitted eta (the fit uses the dense design) ...
    assert cd.n_coef == fit.coef.shape[0]
    diff = float(np.max(np.abs(cd.xb(fit.coef) - fit.eta)) / np.max(np.abs(fit.eta)))
    margin(
        "compact design", "xbd(hgam design, hgam coef) vs eta, max rel", diff, "1e-8 rel", "xbd_exit_formula"
    )
    assert diff < GATE
    # ... and with mgcv's coefficients it is mgcv's Xbd.
    xb = np.asarray(ref["xb"], dtype=np.float64)
    diff_mgcv = float(np.max(np.abs(cd.xb(np.asarray(ref["beta"])) - xb)) / np.max(np.abs(xb)))
    margin(
        "compact design", "xbd(hgam design, mgcv coef) vs mgcv Xbd", diff_mgcv, "1e-8 rel", "xbd_exit_formula"
    )
    assert diff_mgcv < GATE


def test_compact_design_refuses_terms_it_does_not_port(exit_fit):
    _, seen = exit_fit
    model = seen["model"]

    def with_term(old_label: str, **changes) -> object:
        terms = tuple(dataclasses.replace(t, **changes) if t.label == old_label else t for t in model.terms)
        return dataclasses.replace(model, terms=terms)

    # a factor by on cr is ported (tests/test_factor_by_discrete.py); on tp it is still refused
    with pytest.raises(HgamNotImplementedError, match="by variable on a 'tp' term"):
        compact_design(
            with_term("s(AttdAge)", basis="tp", knots=None, by_factor="FaceSize", by_level=1, n_levels=2),
            seen["data"],
            seen["y"],
        )
    with pytest.raises(HgamNotImplementedError, match="without both main effects"):
        mains = tuple(t for t in model.terms if t.label not in ("FaceSize", "Smoke"))
        compact_design(dataclasses.replace(model, terms=mains), seen["data"], seen["y"])
    with pytest.raises(HgamNotImplementedError, match="basis='tp'"):
        compact_design(with_term("s(PolYear)", basis="tp", knots=None), seen["data"], seen["y"])
