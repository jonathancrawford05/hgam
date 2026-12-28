"""REML gams on designs with a direction the data cannot identify, held to ``mgcv::gam``
(make_fixtures.R section 77).

Three things are held here:

- 77a, the start of the search. ``estimate.gam`` (mgcv.r) takes ``initial.spg``'s smoothing parameters from
  the whole design; the redundant coefficient is dropped later, inside each fit. hgam 0.5.0 took them from its
  pivoted design, which moved every start by a decade on these draws, and stopped 0.49 and 9.3e-3 from mgcv on
  the linear predictor.
- 77b, ``ti(age, dur)`` beside its main effects on a grid with gaps. mgcv's ``gam.side`` (mgcv.r) deletes ti
  columns there up to 1.9-1, where it ignores the penalties, and keeps them all since 1.9-2. hgam follows the
  pinned version.
- 77c, a design where the current ``gam.side`` deletes a column too. hgam does not port it: a direction with
  no data and no penalty is what its rank pivot removes (:mod:`hgam.engine.gam_rank_pivot`), so the
  fitted model is the same.
"""

import warnings

import numpy as np
import pytest

from hgam.engine import gam_model
from hgam.errors import HgamRankDeficiencyWarning
from hgam.frontend.api import gam

ETA_ATOL = 1e-3
SE_RTOL = 1e-2

F_START = (
    'y ~ f + s(x, bs="cr", k=8) + s(z, bs="cr", k=5) + ti(x, z, bs="cr", k=c(8, 5)) '
    '+ s(x, bs="cr", k=8, by=f) + offset(lE)'
)
F_GAPS = 'y ~ s(age, bs="cr", k=13) + s(dur, bs="cr", k=6) + ti(age, dur, bs="cr", k=c(13, 6)) + offset(lE)'
F_CROSS = 'y ~ s(x, bs="cr", k=6) + s(z, bs="cr", k=6) + ti(x, z, bs="cr", k=c(5, 5))'


def _columns(fx: dict) -> dict[str, np.ndarray]:
    """Numeric columns as float64; factor columns (written by jsonlite as strings) as string arrays."""
    rows = fx["data"]
    out: dict[str, np.ndarray] = {}
    for name in rows[0]:
        values = [r[name] for r in rows]
        out[name] = np.asarray(values) if isinstance(values[0], str) else np.asarray(values, dtype=np.float64)
    return out


def _within_edf_gate(got: float, ref: float) -> bool:
    return abs(got - ref) <= max(0.05, 0.01 * abs(ref))


def _hold_fit(fit, data: dict, fx: dict, margin, item: str, name: str) -> None:
    """Labels, eta, se and the total edf at their gates. The per-term edf is each test's own."""
    assert fit.converged
    assert list(fit.smooth_labels) == fx["labels"]
    assert fit.log_lambda.size == len(fx["sp"])
    eta, se = fit.predict(data, se_fit=True)
    eta_diff = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_diff = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    margin(item, "eta, max abs", eta_diff, "1e-3", name)
    margin(item, "se, max relative", se_diff, "1e-2", name)
    margin(item, "edf total, abs", abs(fit.edf_total - fx["edf_total"]), "0.05 or 1%", name)
    assert eta_diff < ETA_ATOL
    assert se_diff < SE_RTOL
    assert _within_edf_gate(fit.edf_total, fx["edf_total"])


@pytest.mark.parametrize("case", [0, 1])
def test_the_search_starts_where_mgcv_starts(load_fixture, margin, monkeypatch, case: int) -> None:
    name = "gam_poisson_redundant_start_reml"
    fx = load_fixture(name)["cases"][case]
    data = _columns(fx)
    starts = []
    search = gam_model.newton_select_lambdas

    def spy(*args, **kwargs):
        starts.append(kwargs["x0"])
        return search(*args, **kwargs)

    monkeypatch.setattr(gam_model, "newton_select_lambdas", spy)
    with pytest.warns(HgamRankDeficiencyWarning):
        fit = gam(F_START, data, "poisson", method="REML")
    assert len(starts) == 1
    np.testing.assert_allclose(10.0 ** starts[0], fx["start"], rtol=1e-8)

    assert fit.coef_full.size == fx["n_coef"]
    assert fit.coef_full.size - len(fit.pivoted_columns) == fx["rank"]
    _hold_fit(fit, data, fx, margin, "Start of a rank-deficient REML gam (77a)", name)
    # The redundant direction is linear in x, shared by s(x) and its by copies: their edf is gated on the sum.
    ref = dict(zip(fx["labels"], fx["edf"], strict=True))
    shared = ["s(x)", "s(x):fNS", "s(x):fS"]
    assert _within_edf_gate(sum(fit.edf_per_term[t] for t in shared), sum(ref[t] for t in shared))
    for label in set(ref) - set(shared):
        assert _within_edf_gate(fit.edf_per_term[label], ref[label]), label


def test_ti_on_a_grid_with_gaps_keeps_its_columns_as_mgcv_does(load_fixture, margin) -> None:
    name = "gam_poisson_ti_gaps_reml"
    fx = load_fixture(name)
    assert (
        fx["deleted"] == [] and len(fx["deleted_without_penalties"]) > 0
    )  # the design tells the rules apart
    data = _columns(fx)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HgamRankDeficiencyWarning)
        fit = gam(F_GAPS, data, "poisson", method="REML")
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    _hold_fit(fit, data, fx, margin, "ti on a grid with gaps (77b)", name)
    for label, ref in zip(fx["labels"], fx["edf"], strict=True):
        assert _within_edf_gate(fit.edf_per_term[label], ref), label


def test_a_ti_column_mgcv_deletes_is_pivoted_out(load_fixture, margin) -> None:
    name = "gam_poisson_ti_cross_reml"
    fx = load_fixture(name)
    assert len(fx["deleted"]) == 1
    data = _columns(fx)
    with pytest.warns(HgamRankDeficiencyWarning):
        fit = gam(F_CROSS, data, "poisson", method="REML")
    # mgcv deletes the column at set-up; hgam keeps its place in the full layout and pivots one out.
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert len(fit.pivoted_columns) == 1
    # The direction runs through every smooth, so only the total edf is gated.
    _hold_fit(fit, data, fx, margin, "ti beside main effects, a column deleted (77c)", name)
