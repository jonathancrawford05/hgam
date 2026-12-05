"""R's link functions at the extremes, and the whole-year benchmark frame (``make_fixtures.R`` section 55).

hgam's logit, cloglog and log links are R's (``stats::make.link`` and family.c's ``logit_linkinv`` /
``logit_mu_eta``), which every mgcv family uses unchanged: ``mu`` held inside the family's range and ``d mu /
d eta`` floored at ``DBL_EPSILON``. Without those bounds a P-IRLS step that overshot to a large ``eta`` gave
``mu = 1`` exactly under cloglog, an infinite binomial deviance, and ``bam_fitd: non-finite deviance`` on the
whole-year frame, where mgcv converges (0.2, 2026-12-05).
"""

import importlib.util
import sys
from pathlib import Path

import numpy as np
import pytest

from hgam.engine.gam_family import binomial_cloglog, binomial_logit, poisson_log

BENCH = Path(__file__).resolve().parent.parent / "benchmarks"
LINKS = {"logit": binomial_logit, "cloglog": binomial_cloglog, "log": poisson_log}


def _load(name: str):
    spec = importlib.util.spec_from_file_location(f"bench_{name}", BENCH / f"{name}.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("name", list(LINKS))
def test_links_are_rs_at_the_extremes(load_fixture, name, margin):
    ref = load_fixture("family_links_extremes")
    eta = np.asarray(ref["eta"], dtype=np.float64)
    link = LINKS[name]().link
    for part, got in (("linkinv", link.linkinv(eta)), ("mu_eta", link.mu_eta(eta))):
        # jsonlite writes R's Inf (exp(800) under the log link) as the string "Inf".
        want = np.asarray([float(v) for v in ref["links"][name][part]], dtype=np.float64)
        np.testing.assert_array_equal(np.isinf(got), np.isinf(want), err_msg=f"{name} {part}")
        finite = np.isfinite(want)
        diff = float(np.max(np.abs(got[finite] / want[finite] - 1.0)))
        margin(f"{name} link", f"{part}, max rel", diff, "1e-8 rel", "family_links_extremes")
        assert diff < 1e-8, (name, part)


@pytest.mark.parametrize("name", list(LINKS))
def test_observed_weight_link_term_is_gam_fit3s(load_fixture, name, margin):
    """``g''/g'`` in the observed-information weight, as gam.fit3 forms it: ``d2link(mu) * mu.eta(eta)``
    with ``fix.family.link``'s ``d2link`` at R's bounded ``mu`` (section 55a), over the whole grid, bounds
    included.
    hgam forms it as ``-d2mu_deta2 / mu_eta^2``."""
    ref = load_fixture("family_links_extremes")
    eta = np.asarray(ref["eta"], dtype=np.float64)
    link = LINKS[name]().link
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        got = -link.d2mu_deta2(eta) / link.mu_eta(eta) ** 2
    want = np.asarray([float(v) for v in ref["links"][name]["g2_over_g1"]], dtype=np.float64)
    finite = np.isfinite(want)
    np.testing.assert_array_equal(np.isfinite(got), finite, err_msg=name)
    diff = float(np.max(np.abs(got[finite] - want[finite]) / np.maximum(np.abs(want[finite]), 1.0)))
    margin(f"{name} link", "g''/g' (observed weight), max rel", diff, "1e-8 rel", "family_links_extremes")
    assert diff < 1e-8, name


def test_cloglog_mu_stays_inside_zero_one():
    eps = np.finfo(np.float64).eps
    mu = binomial_cloglog().link.linkinv(np.array([-1000.0, -40.0, 3.6, 4.0, 40.0, 1000.0]))
    assert mu.min() >= eps and mu.max() <= 1.0 - eps


def test_whole_year_frame_fits_and_meets_key_results(load_fixture, margin):
    ref = load_fixture("bench_whole_years_20000")
    large_frame, compare = _load("large_frame"), _load("compare")
    result = large_frame.run(20000, repeats=1, whole_years=True)
    assert result["converged"]
    rows = compare.key_result_rows(result, ref)
    assert all(r.ok for r in rows), compare.table(rows)
    eta = np.max(np.abs(np.asarray(result["eta"]) - np.asarray(ref["eta"])))
    se = np.max(np.abs(np.asarray(result["se"]) / np.asarray(ref["se"]) - 1))
    edf = max(abs(result["edf"][t] - v) for t, v in ref["edf"].items())
    margin("whole-year frame, n = 2e4", "eta, max abs", eta, "1e-3 abs", "bench_whole_years_20000")
    margin("whole-year frame, n = 2e4", "se, max rel", se, "1% rel", "bench_whole_years_20000")
    margin(
        "whole-year frame, n = 2e4", "per-term edf, max abs", edf, "0.05 abs or 1%", "bench_whole_years_20000"
    )


def test_pivoted_chol_is_rs_and_mgcvs_rank(load_fixture):
    """``Sl.fitChol``'s factor: R's ``chol(A, pivot = TRUE)`` (``dpstrf``, ``tol = -1``) and the rank
    ``min(attr(R, "rank"), Rrank(R))`` on a rank-5 7 x 7 matrix (section 55c). Past the rank R leaves the
    trailing block unspecified, so only the leading block and pivot are compared."""
    from hgam.frontend.bam_fitd import _pivoted_chol, _r_rank

    ref = load_fixture("pivoted_chol_rank_deficient")
    a = np.asarray(ref["a"], dtype=np.float64)
    r_full, piv, rank = _pivoted_chol(a)
    assert rank == ref["rank"] == 5
    assert _r_rank(np.asarray(ref["r"], dtype=np.float64)) == ref["rrank"]
    assert (piv[:rank] + 1).tolist() == list(ref["pivot"])[:rank]
    want = np.asarray(ref["r"], dtype=np.float64)[:rank, :rank]
    np.testing.assert_allclose(r_full[:rank, :rank], want, rtol=1e-8, atol=1e-8 * abs(want).max())


def test_fit_chol_drops_an_unidentified_direction_instead_of_stopping():
    """A penalised Hessian with an exactly repeated, unpenalised column: mgcv's ``Sl.fitChol`` drops the
    column past the rank and fits; hgam stopped here with "not positive definite" before 2026-12-05."""
    from hgam.frontend.bam_fitd import _fit_chol, penalty_block_structure

    rng = np.random.default_rng(5)
    x = rng.standard_normal((200, 4))
    x[:, 3] = x[:, 2]
    s = np.zeros((4, 4))
    s[0, 0] = s[1, 1] = 1.0
    blocks = (s,)
    out = _fit_chol(
        x.T @ x, x.T @ rng.standard_normal(200), blocks, penalty_block_structure(blocks), np.zeros(1), 1e-8
    )
    assert np.all(np.isfinite(out.beta)) and np.isfinite(out.ldet_xxs)
    assert np.count_nonzero(out.beta[2:]) == 1  # one of the two equal columns is dropped
