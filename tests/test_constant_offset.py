"""A constant offset, and constant prior weights, in a discrete ``bam`` (0.4.0; Polaris-re's use).

mgcv counterpart (mgcv 1.9-4): ``discrete.mf`` (bam.r) pads every column of ``mf0`` to ``maxr`` rows with
``sample(mf0[[i]], maxr - me, replace = TRUE)``. For a numeric column with one value ``v >= 1``, R's
``sample`` draws from ``1:floor(v)``; with ``v < 1`` it repeats ``v``. hgam refused a column with one value
until this port. The offset and ``(weights)`` are padded after every other column and the fit never reads
their padded rows, so the fit is the same either way.

``make_fixtures.R`` section 74 (``bam_discrete_constant_offset``): ``deaths ~ Smoke + s(age, bs="cr")`` on
section 59's frame (10^4 rows), quasipoisson, discrete fREML, ``scale = 1.25``, with a formula offset of
``log(2)`` (74a) or ``log(5)`` (74b), ``log(5)`` with weights 3 on every row (74c), and ``log(5)`` as
``offset=`` (74d). Gates (docs/PRIORITIES.md): eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%,
structure exact.
"""

import importlib.util
import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

from hgam.frontend.api import gam
from hgam.frontend.discrete import _sample_pad
from hgam.frontend.r_rng import RRandom

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "bam_discrete_constant_offset"
RHS = "Smoke + s(age, bs='cr')"
CASES = {
    "offset_small": (f"deaths ~ {RHS} + offset(off_small)", {"weights": "exposure_adj"}),
    "offset_big": (f"deaths ~ {RHS} + offset(off_big)", {"weights": "exposure_adj"}),
    "offset_big_constant_weights": (f"deaths ~ {RHS} + offset(off_big)", {"weights": "w_const"}),
    "argument_offset_big": (f"deaths ~ {RHS}", {"weights": "exposure_adj", "offset": "off_big"}),
}


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location(
        "bench_production_frame_constant_offset", BENCH / "production_frame.py"
    )
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    n = len(data["deaths"])
    data["off_small"] = np.full(n, math.log(2))
    data["off_big"] = np.full(n, math.log(5))
    data["w_const"] = np.full(n, 3.0)
    return ref, data


@pytest.fixture(scope="module")
def fits(setup):
    ref, data = setup
    out = {}
    for case, (formula, kw) in CASES.items():
        out[case] = gam(
            formula, data, "quasipoisson", method="fREML", discrete=True, scale=ref["scale_arg"], **kw
        )
    return out


@pytest.mark.parametrize("case", list(CASES))
def test_fit_meets_the_gates_against_mgcv(setup, fits, case, margin):
    ref, data = setup
    r = ref[case]
    fit = fits[case]
    assert fit.converged
    labels = r["labels"] if isinstance(r["labels"], list) else [r["labels"]]  # write_json unboxes one label
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == r["n_coef"]
    rows = np.asarray(r["rows"]) - 1
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(r["eta"]))))
    _, se = fit.predict(data, se_fit=True)
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(r["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in r["edf"].items())
    label = f"constant offset, bam ({case})"
    margin(label, "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin(label, "se, max rel", d_se, "1% rel", FIXTURE)
    margin(label, "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


@pytest.mark.parametrize("case", list(CASES))
def test_parametric_table_and_null_deviance_meet_the_gates(setup, fits, case, margin):
    ref, _ = setup
    r = ref[case]
    summary = fits[case].summary()
    rows = summary.parametric
    assert rows is not None
    assert [p.name for p in rows] == r["p_table"]["names"]
    d_est = float(np.max(np.abs(np.array([p.estimate for p in rows]) - np.asarray(r["p_table"]["estimate"]))))
    d_se = float(np.max(np.abs(np.array([p.std_error for p in rows]) / np.asarray(r["p_table"]["se"]) - 1)))
    d_null = abs(summary.null_deviance / r["null_deviance"] - 1)
    margin(f"constant offset, p.table ({case})", "estimate, max abs", d_est, "1e-3 abs", FIXTURE)
    margin(f"constant offset, p.table ({case})", "se, max rel", d_se, "1% rel", FIXTURE)
    margin(f"constant offset, null deviance ({case})", "rel", d_null, "1e-10 rel", FIXTURE)
    assert d_est < 1e-3 and d_se < 0.01 and d_null < 1e-10


def test_sample_pad_draws_as_r_does(setup):
    """Section 74f: after ``set.seed(8547)``, ``sample(v, 12, replace = TRUE)`` and the next ``runif(1)`` for
    one value ``v`` below, at and above 1. For ``v >= 1`` R draws from ``1:floor(v)``, with as many random
    bits as that range needs, so the stream moves on by ``v``; below 1 it repeats ``v``."""
    ref, _ = setup
    for case in ref["sample_draws"]:
        rng = RRandom(8547)
        v = float(case["v"])
        draws = _sample_pad("x", np.array([v]), 12, False, rng)
        np.testing.assert_array_equal(draws, np.asarray(case["draws"], dtype=np.float64), err_msg=f"v = {v}")
        assert rng.unif_rand() == pytest.approx(case["next_runif"], rel=0, abs=1e-15), f"v = {v}"


@pytest.mark.parametrize(
    ("formula", "kwargs"),
    [
        # a constant numeric by on a smooth: its padding changes the smooth's constraint (PR #137 review)
        ("deaths ~ Smoke + s(age, bs='cr', by=c_big) + offset(off_big)", {"weights": "exposure_adj"}),
        ("deaths ~ Smoke + s(age, bs='cr', by=c_small) + offset(off_big)", {"weights": "exposure_adj"}),
        # a constant numeric parametric term: not measured against mgcv
        ("deaths ~ Smoke + c_big + s(age, bs='cr') + offset(off_big)", {"weights": "exposure_adj"}),
        # the offset or weights column also used by a term (PR #137 review): mgcv keeps one more coefficient
        ("deaths ~ Smoke + s(age, bs='cr', by=c_big) + offset(c_big)", {"weights": "exposure_adj"}),
        ("deaths ~ Smoke + s(age, bs='cr', by=c_big)", {"weights": "c_big"}),
        ("deaths ~ Smoke + c_big + s(age, bs='cr') + offset(c_big)", {"weights": "exposure_adj"}),
    ],
)
def test_other_one_valued_columns_stay_refused(setup, formula, kwargs):
    ref, data = setup
    n = len(data["deaths"])
    frame = dict(data, c_big=np.full(n, 5.0), c_small=np.full(n, 0.5))
    with pytest.raises(NotImplementedError, match="one distinct value|constant"):
        gam(formula, frame, "quasipoisson", method="fREML", discrete=True, scale=ref["scale_arg"], **kwargs)
