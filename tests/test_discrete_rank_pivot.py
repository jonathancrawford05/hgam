"""A discrete fit's rank pivot and per-term edf without the n-row design (0.2 slice 3c, step 1b, first part).

``fit_engine_bam`` now reads ``X`` for the rank pivot through ``CompactDesign.r_factor`` (TSQR of ``X N``
over blocks of rows) and forms the per-term edf's ``X'WX`` by ``CompactDesign.cross_products``. Neither is
an mgcv function: both are hgam's own route to the same numbers, so they are held to hgam's dense path
(``bam_fit.DENSE_REFERENCE`` set), which the fixtures already hold to mgcv. A decision that moved
(the rank, the eliminated column) would be a behaviour change; a number that moved beyond rounding would
be one too. The key results against mgcv stay with ``tests/test_exit.py`` and
``tests/test_bam_discrete_fixtures.py``, which run this path.
"""

import warnings

import numpy as np
import pytest
from test_bam_discrete_fixtures import F_SZ, _columns
from test_discrete_xwxd import exit_fit_steps  # noqa: F401  (module fixture)

import hgam.frontend.bam_fit as bam_fit
from hgam.engine.gam_model import edf_by_term
from hgam.engine.gam_rank_pivot import dense_xn_factor, directions_through, pivot_kept
from hgam.errors import HgamRankDeficiencyWarning, HgamValidationError
from hgam.frontend.api import gam
from hgam.frontend.discrete_design import CompactDesign, compact_design

ROUNDING = 1e-10


def _singular_values(r: np.ndarray) -> np.ndarray:
    return np.linalg.svd(r, compute_uv=False)


@pytest.mark.parametrize("block_rows", [None, 997, 1])
def test_r_factor_has_the_singular_values_of_x_n(exit_fit_steps, block_rows, margin):  # noqa: F811
    seen = exit_fit_steps
    compact = compact_design(seen["model"], seen["data"], seen["y"])
    x = np.asarray(seen["x"])
    assert compact.width == x.shape[1]
    basis = np.random.default_rng(3).standard_normal((x.shape[1], 6))
    r = compact.r_factor(basis, block_rows=block_rows)
    assert r.shape == (6, 6)
    dense = _singular_values(np.linalg.qr(x @ basis, mode="r"))
    diff = float(np.max(np.abs(_singular_values(r) - dense)) / dense[0])
    margin("r_factor", "singular values of X N, max rel", diff, "rounding", "bam_discrete_exit_formula")
    assert diff < ROUNDING
    # R'R = N'X'X N: the same triangle up to the signs of its rows.
    np.testing.assert_allclose(r.T @ r, (x @ basis).T @ (x @ basis), rtol=1e-10, atol=1e-8 * dense[0] ** 2)


def test_r_factor_refuses_a_basis_of_the_wrong_height(exit_fit_steps):  # noqa: F811
    seen = exit_fit_steps
    compact = compact_design(seen["model"], seen["data"], seen["y"])
    with pytest.raises(HgamValidationError, match="r_factor"):
        compact.r_factor(np.ones((compact.width + 1, 2)))


def test_pivot_kept_through_a_factor_is_pivot_out_on_a_dense_design():
    """Two columns equal (one redundant direction, no penalty): the dense and the callable routes agree."""
    x = np.random.default_rng(0).standard_normal((50, 4))
    x[:, 3] = x[:, 1]
    assert pivot_kept([], dense_xn_factor(x), 4) == (0, 1, 2)
    assert directions_through([], dense_xn_factor(x), 4).shape == (4, 1)


def test_the_exit_fit_has_the_dense_paths_per_term_edf(exit_fit_steps, margin):  # noqa: F811
    """Full rank in both routes. At the compact route's last working weights, the per-term edf
    from its chunked X'WX is the dense design's one to rounding. (The two routes' fits differ by more, eta
    1.3e-8 and sp 2.5e-4 relative: step 1a's cross products sum in another order, which moves where the
    iteration stops.)"""
    seen = exit_fit_steps
    summed: list[np.ndarray] = []
    row_sums = CompactDesign.row_sums

    def capture(self, v):
        summed.append(np.array(v))
        return row_sums(self, v)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(CompactDesign, "row_sums", capture)
        fit = bam_fit.fit_engine_bam(seen["model"], seen["data"], seen["y"])
    assert fit.design.get("kept_columns") is None and seen["fit"].design.get("kept_columns") is None
    assert "x" not in fit.design  # the compact route never forms the n x p design
    x = np.asarray(seen["x"])  # the dense route's, on the data rows
    xtwx = x.T @ (summed[-2][:, None] * x)  # bam_fitd sums w, then w z
    dense = edf_by_term(fit.design, np.diag(fit.vp_override @ xtwx))  # bgam.fitd's diag(PP X'WX); scale 1
    assert dense.keys() == fit.edf_per_term.keys()
    diff = max(abs(fit.edf_per_term[k] - v) for k, v in dense.items())
    margin("per-term edf", "chunked vs dense X'WX, max abs", diff, "rounding", "bam_discrete_exit_formula")
    assert diff < 1e-9


def _f_sz_fit(fx: dict):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = gam(
            F_SZ,
            _columns(fx),
            'binomial(link="cloglog")',
            weights=fx.get("weights", "n"),
            method="fREML",
            discrete=True,
            knots=fx.get("knots"),
        )
    messages = [str(w.message) for w in caught if issubclass(w.category, HgamRankDeficiencyWarning)]
    return fit, messages


def test_a_rank_deficient_discrete_fit_pivots_the_same_column(load_fixture):
    """``f + s(x) + s(f, x, bs="sz")`` without ``select``: the factor's contrasts lie in the sz smooth's null
    space (section 8's shape, on section 13a's data). The compact route finds the same redundant directions,
    eliminates the same columns, warns once with the same message, and gives the dense route's fit."""
    fx = load_fixture("bam_discrete_binomial_cloglog_f_sz_select")
    fit, messages = _f_sz_fit(fx)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "DENSE_REFERENCE", True)
        dense, dense_messages = _f_sz_fit(fx)
    assert len(fit.pivoted_columns) > 0
    assert fit.pivoted_columns == dense.pivoted_columns
    assert fit.design["kept_columns"] == dense.design["kept_columns"]
    assert len(messages) == 1 and messages == dense_messages
    # s(x)'s smoothing parameter stops near exp(21), where the fREML criterion is flat (gradient 9e-6): X beta
    # by Xbd on the compact design rather than x @ beta (1.8e-15 apart) moves the stop by 5e-4 in log sp and
    # eta by 5.0e-7 (with x @ beta on both routes it was 9.7e-10). 1e-6 held that, not more (PR question).
    # R's cloglog link (-expm1 rather than 1 - exp, 2026-12-05) changes rounding in both routes and moves the
    # stop to 1.2e-6 apart on the same ridge; 2e-6 holds that (Jonathan's question on the link-fix PR).
    # Some GitHub runners (same image, Python 3.14.4, numpy 2.5.4; other CPUs) round to 2.70e-6 here, and
    # main failed the same way at 440b1f5 (2.76e-6); 5e-6 holds that (Jonathan on PR #96). A route-vs-route
    # check, far inside the 1e-3 eta gate against mgcv.
    np.testing.assert_allclose(fit.eta, dense.eta, rtol=0, atol=5e-6)
    for label, value in dense.edf_per_term.items():
        assert abs(fit.edf_per_term[label] - value) < 1e-6, label
