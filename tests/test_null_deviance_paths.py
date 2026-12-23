"""The null deviance, deviance explained and ``r.sq`` on each path (docs/PLAN.md 0.3.1, second item; finding
0006).

mgcv counterparts (mgcv 1.9-4): ``bam`` (bam.r) sets ``null.deviance`` at the prior-weighted mean of ``y`` and
ignores the offset; ``gam`` (mgcv.r) refits the intercept with the offset (``glm(y ~ offset(offset))``) when
there is one. ``summary.gam`` (mgcv.r) gives ``dev.expl = (null.deviance - deviance) / null.deviance`` and
``r.sq``, which ignores the offset on both paths.

``make_fixtures.R`` section 73 (``null_deviance_paths``), on section 59's frame (10^4 rows), quasipoisson,
``weights = exposure_adj``: discrete fREML ``bam`` with the offset in the formula, as ``offset=``, and without
one (``scale = 1.25``), and a REML ``gam`` with and without a formula offset. The null deviances depend only
on the data, so they are held at 1e-10 relative; deviance explained and ``r.sq`` follow the fit, so they are
held at 1e-6 absolute, well inside what the eta gate allows.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

from hgam.frontend.api import gam

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "null_deviance_paths"
BAM_RHS = "Smoke + Pfd_NTelite_Eff + s(age, bs='cr') + s(company, bs='re')"
CASES = {
    "bam_formula_offset": (f"deaths ~ {BAM_RHS} + offset(log_exposure_adj)", True, {}),
    "bam_argument_offset": (f"deaths ~ {BAM_RHS}", True, {"offset": "log_exposure_adj"}),
    "bam_no_offset": (f"deaths ~ {BAM_RHS}", True, {}),
    "gam_formula_offset": ("deaths ~ Smoke + s(age, bs='cr') + offset(log_exposure_adj)", False, {}),
    "gam_no_offset": ("deaths ~ Smoke + s(age, bs='cr')", False, {}),
}


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_null_deviance", BENCH / "production_frame.py"
    )
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    return ref, data


def _summary(case: str, data, scale: float):
    formula, discrete, kw = CASES[case]
    if discrete:
        kw = {**kw, "method": "fREML", "discrete": True, "scale": scale}
    else:
        kw = {**kw, "method": "REML"}
    fit = gam(formula, data, "quasipoisson", weights="exposure_adj", **kw)
    assert fit.converged
    return fit.summary()


@pytest.mark.parametrize("case", list(CASES))
def test_null_deviance_deviance_explained_and_r_sq_match_mgcv(setup, case, margin):
    ref, data = setup
    r = ref[case]
    s = _summary(case, data, ref["scale_arg"])
    label = f"summary on {case}"
    d_null = abs(s.null_deviance / r["null_deviance"] - 1)
    d_aware = abs(s.null_deviance_with_offset / r["null_deviance_with_offset"] - 1)
    d_expl = abs(s.deviance_explained - r["dev_expl"])
    d_rsq = abs(s.r_sq - r["r_sq"])
    margin(label, "null deviance, rel", d_null, "1e-10 rel", FIXTURE)
    margin(label, "null deviance with offset, rel", d_aware, "1e-10 rel", FIXTURE)
    margin(label, "deviance explained, abs", d_expl, "1e-6 abs", FIXTURE)
    margin(label, "r.sq, abs", d_rsq, "1e-6 abs", FIXTURE)
    assert d_null < 1e-10 and d_aware < 1e-10
    assert d_expl < 1e-6 and d_rsq < 1e-6


def test_bam_ignores_the_offset_and_gam_does_not(setup):
    """The fixture's own contrast: with an offset, bam's null is the no-offset one and gam's is the refit."""
    ref, _ = setup
    assert ref["bam_formula_offset"]["null_deviance"] == ref["bam_no_offset"]["null_deviance"]
    assert ref["bam_formula_offset"]["null_deviance"] > ref["bam_formula_offset"]["null_deviance_with_offset"]
    assert ref["gam_formula_offset"]["null_deviance"] == pytest.approx(
        ref["gam_formula_offset"]["null_deviance_with_offset"], rel=1e-12
    )
