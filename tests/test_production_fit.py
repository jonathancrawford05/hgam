"""The production formula end to end at 10^5 rows (docs/PLAN.md 0.3, slice 9, second step).

``benchmarks/production_frame.fit`` is Jonathan's production specification as written:
``bam(discrete = TRUE, select = TRUE, scale = 1.25)``, quasipoisson, the offset, prior weights, the ordered
``by`` smooths, two ``ti`` terms and three ``re`` terms (100 companies, 1000 treaties). ``make_fixtures.R``
section 58b (``production_frame_1e5``) records mgcv's fit of the same frame. Gates (docs/PRIORITIES.md, "The
production specification"): structure exact, eta 1e-3 absolute, se 1% relative, per-term edf 0.05 or 1%. The
fit takes the compact design (no n x p matrix): it is 100000 x 1282, above the dense-design budget.

58b also records ``summary.gam``'s tables (slice 9, third step). Every smooth row is ``reTest``'s with the
other ``re`` terms treated as random (``recov``'s ``re`` branch, ``tests/test_re_test_recov.py``). ``X'WX`` is
rank deficient (``company_treaty`` is nested in ``company``). If the fixture's R zeroes the rows
``chol(pivot = TRUE)`` leaves unfactored (the pinned R 4.6.1, as ``bam_r`` does), every row is held to
its gate. If it keeps them (R 4.3.3), mgcv's p-values and ``re`` rows follow those rows, so only Ref.df and
Chi.sq of the non-``re`` rows are held and the rest is reported. p.table is held either way.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hgam.frontend import bam_fit

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
FIXTURE = "production_frame_1e5"


@pytest.fixture(scope="module")
def setup():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        ref = json.load(fh)
    spec = importlib.util.spec_from_file_location("bench_production_frame_fit", BENCH / "production_frame.py")
    assert spec is not None and spec.loader is not None
    pf = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = pf
    spec.loader.exec_module(pf)
    assert (int(ref["companies"]), int(ref["treaties"])) == (100, 1000)
    data = pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))
    seen: dict[str, object] = {}
    original = bam_fit._compact_or_none

    def capture(*args):
        seen["compact"] = original(*args)
        return seen["compact"]

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "_compact_or_none", capture)
        fit = pf.fit(data)
    return ref, data, fit, seen


def test_the_production_fit_takes_the_compact_design(setup):
    _, _, _, seen = setup
    design, refusal = seen["compact"]
    assert design is not None and refusal is None


def test_the_production_fit_meets_the_gates_against_mgcv(setup, margin):
    """58b: structure exact; eta, se and per-term edf at their gates."""
    ref, data, fit, _ = setup
    assert ref["converged"] and not ref["scale_estimated"]
    assert fit.converged
    assert list(fit.smooth_labels) == ref["labels"]
    assert fit.coef.size == ref["n_coef"]
    assert fit.log_lambda.size == ref["n_sp"]
    rows = np.asarray(ref["rows"]) - 1
    _, se = fit.predict(data, se_fit=True)
    d_eta = float(np.max(np.abs(np.asarray(fit.eta)[rows] - np.asarray(ref["eta"]))))
    d_se = float(np.max(np.abs(np.asarray(se)[rows] / np.asarray(ref["se"]) - 1)))
    d_edf = max(abs(fit.edf_per_term[k] - v) / max(0.05, 0.01 * abs(v)) for k, v in ref["edf"].items())
    margin("production fit, 10^5", "eta, max abs", d_eta, "1e-3 abs", FIXTURE)
    margin("production fit, 10^5", "se, max rel", d_se, "1% rel", FIXTURE)
    margin("production fit, 10^5", "edf, fraction of gate", d_edf, "0.05 abs or 1%", FIXTURE)
    assert d_eta < 1e-3 and d_se < 0.01 and d_edf <= 1.0


def test_the_production_summary_against_mgcv(setup, margin):
    """58b: p.table estimate 1e-3 abs and se 1% rel; Ref.df exact, Chi.sq 1% and p 1e-3 or 1% on every smooth
    row held (see the module docstring)."""
    ref, _, fit, _ = setup
    s = fit.summary()
    pt = ref["p_table"]
    assert [r.name for r in s.parametric] == pt["names"]
    d_est = max(abs(r.estimate - e) for r, e in zip(s.parametric, pt["estimate"], strict=True))
    d_pse = max(abs(r.std_error / e - 1) for r, e in zip(s.parametric, pt["se"], strict=True))
    margin("production fit, 10^5", "p.table estimate, max abs", d_est, "1e-3 abs", FIXTURE)
    margin("production fit, 10^5", "p.table se, max rel", d_pse, "1% rel", FIXTURE)
    assert d_est < 1e-3 and d_pse < 0.01
    assert ref["xwx_rank"] < ref["n_coef"]
    every_row = bool(ref["chol_zeroes_trailing"])
    # The merge-deciding tier must zero the rows, or these gates would quietly become "reported".
    assert ref["chol_zeroes_trailing"] or ref["meta"]["tier"] != 3
    rows = {t.label: t for t in s.smooths}
    assert list(rows) == ref["s_names"]
    held = {"chi": 0.0, "p": 0.0}
    reported = {"chi": 0.0, "p": 0.0}
    table = zip(ref["s_names"], ref["random"], ref["s_table"], strict=True)
    for name, rnd, (_, ref_df, chi_sq, p_value) in table:
        row = rows[name]
        d_chi = abs(row.chi_sq / chi_sq - 1)
        d_p = abs(row.p_value - p_value) / max(1e-3, 0.01 * abs(p_value))
        if every_row or not rnd:
            assert row.ref_df == ref_df, name
            held["chi"] = max(held["chi"], d_chi)
        else:
            reported["chi"] = max(reported["chi"], d_chi)
        bucket = held if every_row else reported
        bucket["p"] = max(bucket["p"], d_p)
    margin("production fit, 10^5", "Chi.sq, max rel (held rows)", held["chi"], "1% rel", FIXTURE)
    margin(
        "production fit, 10^5", "p-value, fraction of gate (held rows)", held["p"], "1e-3 abs or 1%", FIXTURE
    )
    margin("production fit, 10^5", "Chi.sq, max rel (reported rows)", reported["chi"], "reported", FIXTURE)
    margin("production fit, 10^5", "p-value, fraction of gate (reported)", reported["p"], "reported", FIXTURE)
    assert held["chi"] < 0.01 and held["p"] <= 1.0


def test_compare_gates_the_production_summary_rows(setup, margin):
    """Slice 9, seventh step: ``benchmarks/compare.py``'s ``summary_rows`` on ``production_frame.py``'s
    ``summary_record`` of the 10^5 fit against 58b (which carries every field ``production_frame.R``'s
    ``prod_summary_record`` writes) passes, and holds what ``test_the_production_summary_against_mgcv`` holds:
    every row from a zeroing R, Ref.df and non-``re`` Chi.sq otherwise."""
    ref, _, fit, _ = setup
    spec = importlib.util.spec_from_file_location("bench_compare_summary", BENCH / "compare.py")
    assert spec is not None and spec.loader is not None
    compare = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = compare
    spec.loader.exec_module(compare)
    pf = sys.modules["bench_production_frame_fit"]
    h = dict(pf.summary_record(fit), frame="production")
    rows = compare.summary_rows(h, ref)
    assert all(r.ok for r in rows), compare.table(rows)
    quantities = [r.quantity for r in rows]
    held = sum(1 for rnd in ref["random"] if ref["chol_zeroes_trailing"] or not rnd)
    assert rows[1].value == f"{held} of {held} exact"
    assert ("Chi.sq, re rows, max rel" in quantities) is not bool(ref["chol_zeroes_trailing"])
    assert compare.main  # the table the ladder prints carries these rows (compare.main adds summary_rows)
