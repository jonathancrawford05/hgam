"""An ordered factor ``by``: ``s(age, by=Smoke_o, bs="cr")`` (docs/PLAN.md 0.3, slice 5, second step; ADR
0004).

mgcv counterpart: ``smoothCon``'s factor-by branch (smooth.r, mgcv 1.9-4): ``if (is.ordered(by) && length(lev)
> 1) lev <- lev[-1]``, so no smooth for the first level and one per other level, each keeping its sum-to-zero
constraint and labelled ``s(age):Smoke_oS``. hgam's ordered factor is ``Factor(..., ordered=True)``; anywhere
but a smooth's ``by`` R codes it with ``contr.poly``, which is not ported, so it is refused by name.

``make_fixtures.R`` section 66 (``ordered_by``), on section 59's production frame (10^4 rows, 10 companies,
100 treaties): ``deaths ~ Smoke + s(age, bs="cr") + s(age, by=Smoke_o, bs="cr", m=1) + s(duration, bs="cr") +
offset(log_exposure_adj)``, a REML poisson ``gam`` and a discrete fREML quasipoisson ``bam`` (the production
path), each with ``predict`` on rows 10001 to 12000. The gam is poisson because the quasipoisson REML gam of
this formula sits on a flat ridge in the by smooth's sp where hgam's newton stops early (its quasipoisson
``score.scale`` is not mgcv's; docs/DEFERRED.md), a difference this slice does not touch. Section 58c
(``production_gaps.ordered_by``) records the same labels and coefficient counts in the production fit's
settings. Gates (docs/PRIORITIES.md): eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import Factor

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "ordered_by"
FORMULA = (
    "deaths ~ Smoke + s(age, bs='cr') + s(age, by=Smoke_o, bs='cr', m=1) + s(duration, bs='cr')"
    " + offset(log_exposure_adj)"
)


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_ordered", BENCH / "production_frame.py"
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
def fits(setup):
    _, data, _ = setup
    return {
        "gam": hgam.gam(FORMULA, data, "poisson", method="REML"),
        "bam": hgam.bam(FORMULA, data, "quasipoisson", discrete=True),
    }


@pytest.mark.parametrize("kind", ["gam", "bam"])
def test_fit_meets_the_gates_against_mgcv(setup, fits, margin, kind):
    """One smooth for the ordered by's second level, labelled as mgcv labels it; eta, se and per-term edf."""
    ref, data, _ = setup
    r = ref[kind]
    fit = fits[kind]
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"] == ["s(age)", "s(age):Smoke_oS", "s(duration)"]
    assert fit.coef.size == r["n_coef"] == 1 + 1 + sum(ref["term_coef"])
    assert fit.log_lambda.size == r["n_sp"]
    rows = np.asarray(r["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    margin(f"ordered by, {kind}", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(f"ordered by, {kind}", "se, max rel", d_se, "1% rel", FIXTURE)
    margin(f"ordered by, {kind}", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


@pytest.mark.parametrize("kind", ["gam", "bam"])
def test_predict_on_new_data_meets_the_gates(setup, fits, margin, kind):
    ref, _, newdata = setup
    r = ref[f"{kind}_predict"]
    eta, se = fits[kind].predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(eta) - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se) / np.asarray(r["se"]) - 1)))
    margin(f"ordered by, {kind} predict", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(f"ordered by, {kind} predict", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01


def test_the_ordered_by_is_the_unordered_by_without_its_first_level(setup):
    """smoothCon builds the same smooth per level for an ordered and an unordered by; ordering only drops the
    first. Fitting with the unordered by's first-level smooth removed is not expressible in a formula, so this
    checks the expansion: the unordered by gives both levels' smooths, the ordered by the second only."""
    _, data, _ = setup
    unordered = dict(data)
    unordered["Smoke_o"] = Factor(np.asarray(data["Smoke_o"].values), levels=["NS", "S"])
    f = "deaths ~ Smoke + s(age, by=Smoke_o, bs='cr') + offset(log_exposure_adj)"
    both = hgam.gam(f, unordered, "quasipoisson", method="REML")
    one = hgam.gam(f, data, "quasipoisson", method="REML")
    assert list(both.smooth_labels) == ["s(age):Smoke_oNS", "s(age):Smoke_oS"]
    assert list(one.smooth_labels) == ["s(age):Smoke_oS"]


def _small(ordered_levels: tuple[str, ...] = ("a", "b", "c")) -> dict:
    rng = np.random.default_rng(66)
    n = 300
    x = rng.uniform(size=n)
    g = np.asarray(ordered_levels)[rng.integers(len(ordered_levels), size=n)]
    return {
        "x": x,
        "y": rng.poisson(np.exp(0.5 + np.sin(3 * x))).astype(np.float64),
        "o": Factor(g, levels=list(ordered_levels), ordered=True),
    }


def test_three_levels_give_two_smooths():
    """Every level but the first gets a smooth (a parametric ordered main effect is refused, so none here)."""
    fit = hgam.gam("y ~ s(x, bs='cr') + s(x, bs='cr', by=o)", _small(), "poisson", method="REML")
    assert list(fit.smooth_labels) == ["s(x)", "s(x):ob", "s(x):oc"]


@pytest.mark.parametrize(
    "formula",
    [
        "y ~ o + s(x, bs='cr')",  # a parametric ordered factor: contr.poly
        "y ~ s(x, bs='cr') + s(o, bs='re')",
        "y ~ s(x, o, bs='fs', xt='cr')",
        "y ~ s(o, x, bs='sz', xt=list(bs='cr'))",
    ],
)
def test_an_ordered_factor_outside_a_by_is_refused_by_name(formula):
    with pytest.raises(HgamNotImplementedError, match="uses the ordered factor 'o'"):
        hgam.gam(formula, _small(), "poisson", method="REML")


def test_an_ordered_categorical_of_another_library_is_refused():
    class Ordered:  # stands in for pandas' Categorical(ordered=True): hgam keeps no pandas dependency
        ordered = True

        def __array__(self, dtype=None, copy=None):
            return np.asarray(["a", "b"] * 150)

    data = _small()
    data["o"] = Ordered()
    with pytest.raises(HgamNotImplementedError, match="ordered categorical of another library"):
        hgam.gam("y ~ s(x, bs='cr', by=o)", data, "poisson", method="REML")
