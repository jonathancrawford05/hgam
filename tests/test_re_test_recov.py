"""``summary.gam``'s smooth-term tests beside random effects: ``recov``'s ``re`` branch (docs/PLAN.md 0.3,
slice 9, third step).

``reTest`` (mgcv.r) treats every other ``bs="re"`` smooth as random through ``recov(b, re, m)``, which reads
bam's ``b$R``: ``chol(X'WX, pivot = TRUE)`` with its columns unpivoted (``hgam.frontend.smooth_tests.bam_r``).
Where ``X'WX`` is rank deficient LAPACK leaves the trailing rows unfactored and mgcv keeps them.

``make_fixtures.R`` section 72 (``re_test_recov``, tier 1):
- 72c holds ``bam_r`` to R's ``chol(pivot = TRUE)`` on a full-rank and a rank-3 matrix.
- 72a has one ``re`` term (``X'WX`` of rank p - 1), so the trailing block is one small diagonal entry.
  Every row meets its gate: Ref.df exact, Chi.sq 1%, p-value 1e-3 or 1%.
- 72b is the production formula on section 59's frame (``X'WX`` of rank p - 11; ``company_treaty`` is
  nested in ``company``). There, mgcv's own rows move when ``X'WX`` changes by 1e-15 relative (three draws
  recorded in the fixture): the trailing block follows ``dpstrf``'s choice among tied pivots. A row whose
  own perturbation spread stays inside the gate is held to the gate. A row whose spread exceeds the gate is
  checked to be one, and hgam's difference is reported, not gated (a question for Jonathan on the pull
  request).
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
def test_bam_r_is_bams_pivoted_cholesky_with_its_trailing_block(ref, case):
    """72c: ``R[, piv] <- chol(A, pivot = TRUE)``; at rank 3 of 6 the unfactored rows are kept, so
    ``R'R != A``."""
    r = ref["bam_r"][case]
    a = np.asarray(r["a"], dtype=np.float64)
    got = bam_r(a)
    np.testing.assert_allclose(got, np.asarray(r["r"]), rtol=0, atol=1e-10 * np.abs(a).max())
    if case == "deficient":
        assert r["rank"] == 3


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
    the p-values and the ``re`` rows' Chi.sq move (which depends on the LAPACK build: with reference LAPACK
    p moves by up to 0.24 and ``s(company_treaty)``'s Chi.sq by 25%) is reported."""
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


def test_production_rows_meet_their_gate_where_mgcv_is_identified(ref, data, pf, margin):
    """72b: Ref.df exact on every row; Chi.sq and p-value at their gates on every row where mgcv's own spread
    (above) stays inside the gate; elsewhere hgam's difference is reported, not gated."""
    r = ref["production"]
    fit = pf.fit(data)
    rows = _rows(fit)
    assert list(rows) == r["s_names"]
    p_spread = _spread(r, 3, "pval")
    chi_spread = _spread(r, 2, "stat")
    gated = {"chi": 0.0, "p": 0.0}
    reported = {"chi": 0.0, "p": 0.0}
    for i, (name, (_, ref_df, chi_sq, p_value)) in enumerate(zip(r["s_names"], r["s_table"], strict=True)):
        row = rows[name]
        assert row.ref_df == ref_df, name
        d_chi = abs(row.chi_sq / chi_sq - 1)
        d_p = abs(row.p_value - p_value) / _p_gate(p_value)
        chi_ok = chi_spread[i] / chi_sq < 0.01
        p_ok = p_spread[i] <= _p_gate(p_value)
        if chi_ok:
            gated["chi"] = max(gated["chi"], d_chi)
        else:
            reported["chi"] = max(reported["chi"], d_chi)
        if p_ok:
            gated["p"] = max(gated["p"], d_p)
        else:
            reported["p"] = max(reported["p"], d_p)
    item = "reTest, production 10^4 (72b)"
    margin(item, "Chi.sq, max rel (identified rows)", gated["chi"], "1% rel", FIXTURE)
    margin(item, "p, fraction of gate (identified)", gated["p"], "1e-3 abs or 1%", FIXTURE)
    margin(item, "Chi.sq, max rel (not identified)", reported["chi"], "reported", FIXTURE)
    margin(item, "p, fraction of gate (not identified)", reported["p"], "reported", FIXTURE)
    assert gated["chi"] < 0.01 and gated["p"] <= 1.0
