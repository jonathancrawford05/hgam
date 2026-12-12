"""``m`` on a ``cr`` smooth (docs/PLAN.md 0.3, slice 5, first step; ADR 0003).

mgcv counterpart: ``s()`` and ``smooth.construct.cr.smooth.spec`` (smooth.r, mgcv 1.9-4). ``s()`` stores
``m`` in ``p.order``; the cr constructor never reads it, so ``s(x, bs="cr", m=1)`` is ``s(x, bs="cr")``.
hgam accepts a numeric ``m`` on cr only and fits exactly what it fits without it.

``make_fixtures.R`` section 58c (``production_gaps``) records mgcv's ``smoothCon`` and fit differences with
and without ``m = 1`` (0). Section 65 (``cr_m``) records, on section 59's production frame (10^4 rows, 10
companies, 100 treaties), a ``bam(discrete = TRUE, select = TRUE)`` quasipoisson fit of ``deaths ~ Smoke +
s(age, bs="cr", m=1) + s(duration, bs="cr", m=c(3, 2)) + offset(log_exposure_adj)``, and its differences
from the fit without ``m`` (0). Gates (docs/PRIORITIES.md): eta 1e-3 absolute, se 1% relative, per-term edf
0.05 or 1%.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
from hgam.errors import HgamNotImplementedError
from hgam.frontend.formula import parse_formula

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "cr_m"
FORMULA = "deaths ~ Smoke + s(age, bs='cr', m=1) + s(duration, bs='cr', m=c(3, 2)) + offset(log_exposure_adj)"
FORMULA_0 = "deaths ~ Smoke + s(age, bs='cr') + s(duration, bs='cr') + offset(log_exposure_adj)"


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_cr_m", BENCH / "production_frame.py"
    )
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    del data["Smoke_o"]  # an ordered factor (slice 5, second step); not used here
    return ref, data


def _bam(formula: str, data: dict):
    return hgam.bam(formula, data, "quasipoisson", discrete=True, select=True)


@pytest.fixture(scope="module")
def fits(setup):
    _, data = setup
    return _bam(FORMULA, data), _bam(FORMULA_0, data)


def test_mgcv_ignores_m_on_cr(load_fixture, setup):
    """58c and 65: in mgcv, m on cr changes nothing, in the basis, the penalty or a discrete select fit."""
    assert load_fixture("production_gaps")["cr_m"] == {"X_diff": 0, "S_diff": 0, "eta_diff": 0}
    ref, _ = setup
    assert ref["diff_without_m"] == {"coef": 0, "eta": 0, "sp": 0}


def test_m_on_cr_parses_to_the_same_term():
    with_m = parse_formula("y ~ s(x, bs='cr', m=1) + s(z, bs='cr', k=6, m=c(3, 2), by=f)")
    without = parse_formula("y ~ s(x, bs='cr') + s(z, bs='cr', k=6, by=f)")
    assert with_m.terms == without.terms


def test_hgam_ignores_m_on_cr_exactly(fits):
    """hgam's fit with m equals its fit without m, bit for bit, as mgcv's does (section 65's zeros)."""
    fit, fit_0 = fits
    np.testing.assert_array_equal(fit.coef, fit_0.coef)
    np.testing.assert_array_equal(fit.eta, fit_0.eta)
    np.testing.assert_array_equal(fit.log_lambda, fit_0.log_lambda)


def test_bam_with_m_on_cr_meets_the_gates_against_mgcv(setup, fits, margin):
    """Section 65: the discrete select fit with m on both cr smooths; structure, eta, se and per-term edf."""
    ref, data = setup
    r = ref["bam"]
    fit, _ = fits
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    assert fit.log_lambda.size == r["n_sp"]
    rows = np.asarray(r["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    margin("m on cr, bam", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("m on cr, bam", "se, max rel", d_se, "1% rel", FIXTURE)
    margin("m on cr, bam", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


@pytest.mark.parametrize(
    ("formula", "message"),
    [
        ("y ~ s(x, m=1)", "argument 'm'"),  # tp, mgcv's default basis, reads m
        ("y ~ s(x, bs='cs', m=1)", "argument 'm'"),
        ("y ~ s(x, bs='ps', m=1)", "argument 'm'"),
        ("y ~ s(x, bs='cr', m=a)", r"m=a in s\(x, bs='cr', m=a\)"),
        ("y ~ s(x, bs='cr', m=c(1, b))", "only a numeric literal"),
        ("y ~ ti(x, z, bs='cr', m=1)", "argument 'm'"),
    ],
)
def test_m_is_refused_off_cr_and_when_not_a_literal(formula, message):
    with pytest.raises(HgamNotImplementedError, match=message):
        parse_formula(formula)
