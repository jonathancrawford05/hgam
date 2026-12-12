"""mgcv's REML score for a free-scale family, as ``newton``'s ``score.scale`` uses it (docs/PLAN.md 0.3).

mgcv counterpart: the scale-unknown ``REML`` of ``gam.fit3`` (gam.fit3.r, mgcv 1.9-4) with ``fix.family.ls``'s
``ls`` (the extended quasi-likelihood for quasipoisson and quasibinomial), and ``newton``'s stopping scale
``score.scale <- abs(log(b$scale.est)) + abs(score)`` (gam.fit3.r). hgam profiles the scale out of its own
score, which differs from mgcv's by ``n/2*log(2*pi)`` for a quasi family; without the difference the stopping
scale is about 90 times mgcv's on section 66's formula, and on the by smooth's flat ridge newton stopped early
(docs/DEFERRED.md, before this slice).

``make_fixtures.R`` section 67 (``ordered_by_quasipoisson_reml``): section 66's formula,
``deaths ~ Smoke + s(age, bs="cr") + s(age, by=Smoke_o, bs="cr", m=1) + s(duration, bs="cr") +
offset(log_exposure_adj)``, as a REML quasipoisson ``gam`` on section 59's frame (10^4 rows), with
``predict`` on rows 10001 to 12000. Section 38a (``gam_quasipoisson_cr_reml``) is a second quasipoisson REML
gam with mgcv's ``gcv.ubre``. Gates (docs/PRIORITIES.md): eta 1e-3 absolute, se 1% relative, per-term edf
0.05 or 1%.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
from hgam.engine import gam_model
from hgam.engine.gam_family import gamma_log, gaussian_identity, quasibinomial_logit, quasipoisson_log
from hgam.engine.gam_reml import mgcv_reml_score_offset

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "ordered_by_quasipoisson_reml"
FORMULA = (
    "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke_o, bs='cr', m=1) + s(duration, bs='cr')"
    " + offset(log_exposure_adj)"
)


def _load(name: str) -> dict:
    from conftest import FIXTURES

    with (FIXTURES / f"{name}.json").open() as fh:
        return json.load(fh)


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {k: np.asarray([r[k] for r in rows], dtype=np.float64) for k in rows[0]}


def _spied_gam(monkeypatch, *args, **kwargs):
    """``hgam.gam`` with the ``newton`` selection it ran (gam()'s default outer iteration, the port)."""
    seen = []
    search = gam_model.newton_select_lambdas

    def spy(*a, **k):
        seen.append(search(*a, **k))
        return seen[-1]

    monkeypatch.setattr(gam_model, "newton_select_lambdas", spy)
    fit = hgam.gam(*args, **kwargs)
    assert len(seen) == 1
    return fit, seen[0]


@pytest.fixture(scope="module")
def setup():
    ref = _load(FIXTURE)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_quasi_reml", BENCH / "production_frame.py"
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


@pytest.fixture(scope="module")
def fitted(setup):
    _, data, _ = setup
    mp = pytest.MonkeyPatch()
    try:
        return _spied_gam(mp, FORMULA, data, "quasipoisson", method="REML")
    finally:
        mp.undo()


def test_offset_is_the_extended_quasi_likelihood_difference() -> None:
    """``fix.family.ls``: quasi ``-nobs/2 log(phi) + sum(log w)/2``, gaussian
    ``-nobs/2 log(2 pi phi) + sum(log w)/2``; hgam's profile has gaussian's form without the weights,
    Gamma's is already mgcv's."""
    y = np.array([0.0, 1.0, 3.0, 7.0])
    w = np.array([1.0, 2.0, 0.0, 0.5])
    blocks = (np.eye(3),)
    log_w = np.log(2.0) + np.log(0.5)
    two_pi = 2.0 * np.log(2.0 * np.pi)
    np.testing.assert_allclose(mgcv_reml_score_offset(quasipoisson_log(), y, blocks), -two_pi, rtol=1e-15)
    np.testing.assert_allclose(
        mgcv_reml_score_offset(quasipoisson_log(), y, blocks, weights=w), -two_pi - log_w / 2, rtol=1e-15
    )
    np.testing.assert_allclose(
        mgcv_reml_score_offset(quasibinomial_logit(), y / 10, blocks, weights=w),
        -two_pi - log_w / 2,
        rtol=1e-15,
    )
    np.testing.assert_allclose(mgcv_reml_score_offset(gaussian_identity(), y, blocks, weights=w), -log_w / 2)
    assert mgcv_reml_score_offset(gaussian_identity(), y, blocks) == 0.0
    assert mgcv_reml_score_offset(gamma_log(), y + 1.0, blocks, weights=w) == 0.0


def test_score_plus_offset_is_gcv_ubre_on_section_67(setup, fitted, margin) -> None:
    """hgam's REML score plus the offset is mgcv's ``m$gcv.ubre`` (scale-unknown REML at its optimum)."""
    ref, data, _ = setup
    fit, selection = fitted
    offset = mgcv_reml_score_offset(
        quasipoisson_log(), np.asarray(data["deaths"], dtype=np.float64), (np.eye(1),)
    )
    d = abs(fit.reml_score + offset - ref["gam"]["reml"])
    margin("quasipoisson REML score, 67", "hgam + offset vs gcv.ubre, abs (reported)", d, "-", FIXTURE)
    np.testing.assert_allclose(fit.reml_score + offset, ref["gam"]["reml"], rtol=1e-6)
    # newton's stopping scale is now of mgcv's size (about 1e2), not hgam's profile's (about 9.3e3).
    assert selection.score_scale < 2.0 * abs(ref["gam"]["reml"]) + abs(np.log(ref["gam"]["scale"])) + 1.0


def test_score_plus_offset_is_gcv_ubre_on_section_38a(monkeypatch) -> None:
    name = "gam_quasipoisson_cr_reml"
    fx = _load(name)
    data = _columns(fx["data"])
    fit, _ = _spied_gam(monkeypatch, fx["formula"].replace("'", '"'), data, "quasipoisson", method="REML")
    y = np.asarray(data[fx["formula"].split("~")[0].strip()], dtype=np.float64)
    offset = mgcv_reml_score_offset(quasipoisson_log(), y, (np.eye(1),))
    np.testing.assert_allclose(fit.reml_score + offset, fx["reml"], rtol=1e-6)
    assert abs(fit.reml_score - fx["reml"]) > 100.0  # without the offset hgam's score is its profile's


def test_fit_meets_the_gates_against_mgcv(setup, fitted, margin) -> None:
    """At default ``conv.tol`` newton stops where mgcv's does: eta, se and per-term edf at their gates."""
    ref, data, _ = setup
    r = ref["gam"]
    fit, selection = fitted
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    rows = np.asarray(r["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    label = "quasipoisson REML gam, 67"
    margin(label, "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(label, "se, max rel", d_se, "1% rel", FIXTURE)
    margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    margin(
        label,
        "iterations, abs(hgam - mgcv) (reported)",
        abs(selection.n_iterations - r["outer_iter"]),
        "-",
        FIXTURE,
    )
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_predict_on_new_data_meets_the_gates(setup, fitted, margin) -> None:
    ref, _, newdata = setup
    r = ref["gam_predict"]
    eta, se = fitted[0].predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(eta) - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se) / np.asarray(r["se"]) - 1)))
    margin("quasipoisson REML gam predict, 67", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("quasipoisson REML gam predict, 67", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01
