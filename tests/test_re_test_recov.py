"""``summary.gam``'s smooth-term tests beside random effects: ``recov``'s ``re`` branch (docs/PLAN.md 0.3,
slice 9, third step).

``reTest`` (mgcv.r) treats every other ``bs="re"`` smooth as random through ``recov(b, re, m)``, which reads
bam's ``b$R``: ``chol(X'WX, pivot = TRUE)`` with its columns unpivoted (``hgam.frontend.smooth_tests.bam_r``).
Where ``X'WX`` is rank deficient, ``dpstrf`` leaves the trailing rows unfactored. The pinned oracle's R
(4.6.1) returns them as zero, and ``bam_r`` follows it; R 4.3.3 (the session's tier-1 R) kept them, and mgcv's
``recov`` rows then follow those rows, which move with rounding. Each fixture records which its R does
(``chol_zeroes_trailing``). From a zeroing R every row is held to its gate. From an R that keeps the rows,
only what does not depend on them is held (Ref.df and Chi.sq of the rows that are not ``re`` terms), and the
rest is reported.

``make_fixtures.R`` section 72 (``re_test_recov``):
- 72c holds ``bam_r`` to R's ``chol(pivot = TRUE)`` on a full-rank and a rank-3 matrix.
- 72a has one ``re`` term (``X'WX`` of rank p - 1, so no unfactored rows to speak of): every row at its gate.
- 72b is the production formula on section 59's frame (``X'WX`` of rank p - 11; ``company_treaty`` is
  nested in ``company``), with mgcv's own rows under three 1e-15 perturbations of ``X'WX``.
"""

import json

import numpy as np
import pytest

import hgam
from hgam.frontend.smooth_tests import bam_r

FIXTURE = "re_test_recov"
F72A = (
    'deaths ~ Smoke + s(age, bs="cr") + s(age, by=Smoke_o, bs="cr", m=1) + s(duration, bs="cr")'
    ' + s(duration, by=Smoke_o, bs="cr", m=1) + ti(AA, log_Face_Ct, bs="cr") + s(company, bs="re")'
    " + offset(log_exposure_adj)"
)


def _p_gate(ref: float) -> float:
    return max(1e-3, 0.01 * abs(ref))


@pytest.fixture(scope="module")
def ref():
    from conftest import FIXTURES

    with (FIXTURES / f"{FIXTURE}.json").open() as fh:
        return json.load(fh)


@pytest.fixture(scope="module")
def pf():
    import importlib.util
    import sys
    from pathlib import Path

    path = Path(__file__).resolve().parent.parent / "benchmarks" / "production_frame.py"
    spec = importlib.util.spec_from_file_location("bench_production_frame_re_test", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def data(ref, pf):
    return pf.frame(int(ref["n"]), int(ref["companies"]), int(ref["treaties"]))


def _rows(fit) -> dict:
    return {t.label: t for t in fit.summary().smooths}


@pytest.mark.parametrize("case", ["full", "deficient"])
def test_bam_r_is_bams_pivoted_cholesky(ref, case):
    """72c: ``R[, piv] <- chol(A, pivot = TRUE)``. At rank 3 of 6 the rows past the rank are zero in ``bam_r``
    (the pinned R); against an R that keeps them, only the first ``rank`` rows are compared."""
    r = ref["bam_r"][case]
    a = np.asarray(r["a"], dtype=np.float64)
    want = np.asarray(r["r"])
    got = bam_r(a)
    rows = slice(None) if case == "full" or ref["chol_zeroes_trailing"] else slice(0, r["rank"])
    np.testing.assert_allclose(got[rows], want[rows], rtol=0, atol=1e-10 * np.abs(a).max())
    if case == "deficient":
        assert r["rank"] == 3
        assert not np.any(got[3:])


def test_one_re_term_every_row_meets_its_gate(ref, data, margin):
    """72a: every smooth beside ``s(company)`` takes ``recov``'s ``re`` branch; ``s(company)`` takes the
    ``length(re) < 1`` branch. Ref.df exact, Chi.sq 1%, p-value 1e-3 or 1%."""
    r = ref["one_re"]
    assert r["random"] == [lab == "s(company)" for lab in r["labels"]]
    assert r["xwx_rank"] == r["n_coef"] - 1
    fit = hgam.bam(
        F72A,
        data=data,
        family="quasipoisson",
        weights="exposure_adj",
        method="fREML",
        discrete=True,
        select=True,
        scale=float(ref["scale_arg"]),
        nthreads=1,
    )
    rows = _rows(fit)
    assert list(rows) == r["s_names"]
    d_chi = d_p = 0.0
    for name, (_, ref_df, chi_sq, p_value) in zip(r["s_names"], r["s_table"], strict=True):
        row = rows[name]
        assert row.ref_df == ref_df, name
        d_chi = max(d_chi, abs(row.chi_sq / chi_sq - 1))
        d_p = max(d_p, abs(row.p_value - p_value) / _p_gate(p_value))
    margin("reTest beside one re (72a)", "Chi.sq, max rel", d_chi, "1% rel", FIXTURE)
    margin("reTest beside one re (72a)", "p-value, fraction of gate", d_p, "1e-3 abs or 1%", FIXTURE)
    assert d_chi < 0.01 and d_p <= 1.0
    # The fixture's p-values are not all 0: s(age):Smoke_oS is near 0.09.
    assert max(row[3] for row in r["s_table"]) > 0.05


def _spread(r: dict, column: int, key: str) -> list[float]:
    base = [row[column] for row in r["s_table"]]
    return [max(abs(d[key][i] - base[i]) for d in r["perturbed"]) for i in range(len(base))]


def test_production_rows_mgcvs_own_rounding_sensitivity_is_recorded(ref, margin):
    """72b: under X'WX x (1 + 1e-15 E) the non-``re`` Chi.sq and every Ref.df of mgcv's own rows stay; how far
    the p-values and the ``re`` rows' Chi.sq move is reported (with R 4.3.3, which keeps the unfactored rows,
    p moves by up to 0.24 and ``s(company_treaty)``'s Chi.sq by 25%)."""
    r = ref["production"]
    assert r["xwx_rank"] < r["n_coef"] - 1
    base_p = [row[3] for row in r["s_table"]]
    p_spread = _spread(r, 3, "pval")
    chi = [row[2] for row in r["s_table"]]
    chi_spread = [s / c for s, c in zip(_spread(r, 2, "stat"), chi, strict=True)]
    for name, rnd, s in zip(r["s_names"], r["random"], chi_spread, strict=True):
        if not rnd:
            assert s < 1e-8, name
    item = "mgcv's own reTest under X'WX x (1 + 1e-15 E) (72b)"
    margin(
        item,
        "p, max move / gate",
        max(s / _p_gate(p) for s, p in zip(p_spread, base_p, strict=True)),
        "reported",
        FIXTURE,
    )
    margin(item, "Chi.sq, max rel move (re rows)", max(chi_spread), "reported", FIXTURE)
    margin(item, "max |crossprod(b$R) - X'WX|", float(r["r_minus_xwx"]), "reported", FIXTURE)
    for d in r["perturbed"]:
        assert d["rank"] == [row[1] for row in r["s_table"]]


def test_production_rows_meet_their_gate(ref, data, pf, margin):
    """72b: from a zeroing R, every row at its gate (Ref.df exact, Chi.sq 1%, p 1e-3 or 1%). From an R that
    keeps the unfactored rows, Ref.df and Chi.sq of the non-``re`` rows at their gates, the rest reported."""
    r = ref["production"]
    every_row = bool(ref["chol_zeroes_trailing"])
    # The merge-deciding tier must zero the rows, or these gates would quietly become "reported".
    assert ref["chol_zeroes_trailing"] or ref["meta"]["tier"] != 3
    fit = pf.fit(data)
    rows = _rows(fit)
    assert list(rows) == r["s_names"]
    gated = {"chi": 0.0, "p": 0.0}
    reported = {"chi": 0.0, "p": 0.0}
    table = zip(r["s_names"], r["random"], r["s_table"], strict=True)
    for name, rnd, (_, ref_df, chi_sq, p_value) in table:
        row = rows[name]
        held = every_row or not rnd
        if held:
            assert row.ref_df == ref_df, name
        d_chi = abs(row.chi_sq / chi_sq - 1)
        d_p = abs(row.p_value - p_value) / _p_gate(p_value)
        bucket = gated if held else reported
        bucket["chi"] = max(bucket["chi"], d_chi)
        if every_row:
            gated["p"] = max(gated["p"], d_p)
        else:
            reported["p"] = max(reported["p"], d_p)
    item = "reTest, production 10^4 (72b)"
    margin(item, "Chi.sq, max rel (held rows)", gated["chi"], "1% rel", FIXTURE)
    margin(item, "p, fraction of gate (held rows)", gated["p"], "1e-3 abs or 1%", FIXTURE)
    margin(item, "Chi.sq, max rel (reported rows)", reported["chi"], "reported", FIXTURE)
    margin(item, "p, fraction of gate (reported rows)", reported["p"], "reported", FIXTURE)
    assert gated["chi"] < 0.01 and gated["p"] <= 1.0
