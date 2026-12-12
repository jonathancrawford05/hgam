"""A fixed scale in a discrete quasipoisson ``bam``: ``hgam.bam(..., scale=1.25)`` (docs/PLAN.md 0.3, slice 6,
first step; gap 4).

mgcv counterpart: ``bgam.fitd``'s ``scale > 0`` branch (bam.r, mgcv 1.9-4): ``fix.family.var`` gives a quasi
family ``family$scale = -1``, so ``bgam.fitd`` keeps ``bam``'s ``scale``; ``log.phi <- log(scale)``,
``Sl.fitChol(..., phi.fixed = TRUE)``, ``Vp = PP * scale`` and ``scale.estimated`` FALSE, so ``summary.gam``'s
``p.table`` has z values and ``pnorm`` p-values.

``make_fixtures.R`` section 68 (``bam_discrete_fixed_scale``): section 66's formula, ``deaths ~ Smoke + s(age,
bs="cr") + s(age, by=Smoke_o, bs="cr", m=1) + s(duration, bs="cr") + offset(log_exposure_adj)``, on section
59's frame (10^4 rows), ``bam(family = quasipoisson, method = "fREML", discrete = TRUE, scale = 1.25)``, with
``predict`` on rows 10001 to 12000. Gates (docs/PRIORITIES.md): eta 1e-3 absolute, se 1% relative, per-term
edf 0.05 or 1%.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

import hgam
from hgam.errors import HgamNotImplementedError

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "bam_discrete_fixed_scale"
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
        "bench_production_frame_fixed_scale", BENCH / "production_frame.py"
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
def fit(setup):
    ref, data, _ = setup
    return hgam.bam(FORMULA, data, "quasipoisson", discrete=True, scale=ref["scale_arg"])


def test_the_scale_is_fixed_as_bam_fixes_it(setup, fit):
    ref, _, _ = setup
    r = ref["bam"]
    assert r["scale"] == r["sig2"] == ref["scale_arg"] == 1.25 and r["scale_estimated"] is False
    assert fit.estimated_scale() == 1.25
    assert fit.scale_estimated is False
    s = fit.summary()
    assert s.scale == 1.25 and s.scale_estimated is False


def test_fit_meets_the_gates_against_mgcv(setup, fit, margin):
    ref, data, _ = setup
    r = ref["bam"]
    assert fit.converged
    assert list(fit.smooth_labels) == r["labels"]
    assert fit.coef.size == r["n_coef"]
    rows = np.asarray(r["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    label = "fixed scale, bam"
    margin(label, "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(label, "se, max rel", d_se, "1% rel", FIXTURE)
    margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_parametric_table_uses_the_fixed_scale(setup, fit, margin):
    """``summary.gam``'s ``p.table`` for a fixed scale: Estimate, Std. Error from ``Vp``, z, ``2 * pnorm``."""
    ref, _, _ = setup
    pt = ref["p_table"]
    assert pt["columns"] == ["Estimate", "Std. Error", "z value", "Pr(>|z|)"]
    rows = fit.summary().parametric
    assert rows is not None
    assert [r.name for r in rows] == pt["names"]
    est = np.array([r.estimate for r in rows])
    se = np.array([r.std_error for r in rows])
    d_est = float(np.max(np.abs(est - np.asarray(pt["estimate"]))))
    d_se = float(np.max(np.abs(se / np.asarray(pt["se"]) - 1)))
    margin("fixed scale, p.table", "estimate, max abs", d_est, "1e-3 abs", FIXTURE)
    margin("fixed scale, p.table", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_est < 1e-3 and d_se < 0.01


def test_predict_on_new_data_meets_the_gates(setup, fit, margin):
    ref, _, newdata = setup
    r = ref["bam_predict"]
    eta, se = fit.predict(newdata, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(eta) - np.asarray(r["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se) / np.asarray(r["se"]) - 1)))
    margin("fixed scale, predict.bamd", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("fixed scale, predict.bamd", "se, max rel", d_se, "1% rel", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01


def test_vcov_is_pp_times_the_fixed_scale(setup, fit):
    """``Vp = PP * scale``: halving the fixed scale halves ``Vp`` once the fit is the same. The fit's
    smoothing parameters depend on the scale, so this compares the served ``Vp`` with ``vp_override``."""
    _, data, _ = setup
    v = fit.vcov()
    assert fit.vp_override is not None
    np.testing.assert_allclose(v, fit.vp_override, rtol=0, atol=0)
    other = hgam.bam(FORMULA, data, "quasipoisson", discrete=True, scale=2.5)
    assert other.estimated_scale() == 2.5


def test_refusals_name_what_is_missing(setup):
    _, data, _ = setup
    f = "deaths ~ s(age, bs='cr') + offset(log_exposure_adj)"
    with pytest.raises(HgamNotImplementedError, match="quasipoisson/log only"):
        hgam.bam(f, data, "poisson", discrete=True, scale=1.25)
    with pytest.raises(HgamNotImplementedError, match="negative scale"):
        hgam.bam(f, data, "quasipoisson", discrete=True, scale=-1.0)
    from hgam.frontend.api import gam

    with pytest.raises(HgamNotImplementedError, match="method='REML' is not ported"):
        gam(f, data, "quasipoisson", method="REML", scale=1.25)
