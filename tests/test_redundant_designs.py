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
- 77c, designs where the current ``gam.side`` deletes a column too. ``hgam.engine.gam_side`` ports it: the
  same column goes, before the starting values are taken and from ``predict``'s design.
"""

import warnings

import numpy as np
import pytest

from hgam.engine import gam_model
from hgam.errors import HgamNotImplementedError, HgamRankDeficiencyWarning
from hgam.frontend import api
from hgam.frontend.api import gam

ETA_ATOL = 1e-3
SE_RTOL = 1e-2

F_START = (
    'y ~ f + s(x, bs="cr", k=8) + s(z, bs="cr", k=5) + ti(x, z, bs="cr", k=c(8, 5)) '
    '+ s(x, bs="cr", k=8, by=f) + offset(lE)'
)
F_GAPS = 'y ~ s(age, bs="cr", k=13) + s(dur, bs="cr", k=6) + ti(age, dur, bs="cr", k=c(13, 6)) + offset(lE)'
F_CROSS = 's(x, bs="cr", k=6) + s(z, bs="cr", k=6) + ti(x, z, bs="cr", k=c({k}, {k}))'
CROSS = (
    "y ~ " + F_CROSS.format(k=5),
    "y ~ " + F_CROSS.format(k=6),
    "y ~ g + " + F_CROSS.format(k=5) + ' + s(x, bs="cr", k=6, by=g)',
)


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
    """Labels, eta, se and the total edf at their gates; :func:`_hold_edf` holds the terms."""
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


def _hold_edf(fit, fx: dict, shared: tuple[str, ...] = ()) -> None:
    """Per-term edf at its gate, and the terms a redundant direction runs through on their sum."""
    ref = dict(zip(fx["labels"], fx["edf"], strict=True))
    assert _within_edf_gate(sum(fit.edf_per_term[t] for t in shared), sum(ref[t] for t in shared))
    for label in set(ref) - set(shared):
        assert _within_edf_gate(fit.edf_per_term[label], ref[label]), label


@pytest.fixture
def starts(monkeypatch) -> list[np.ndarray]:
    """The smoothing parameters each REML search of the test starts from."""
    seen: list[np.ndarray] = []
    search = gam_model.newton_select_lambdas

    def spy(*args, **kwargs):
        seen.append(10.0 ** kwargs["x0"])
        return search(*args, **kwargs)

    monkeypatch.setattr(gam_model, "newton_select_lambdas", spy)
    return seen


@pytest.mark.parametrize("case", [0, 1])
def test_the_search_starts_where_mgcv_starts(load_fixture, margin, starts, case: int) -> None:
    name = "gam_poisson_redundant_start_reml"
    fx = load_fixture(name)["cases"][case]
    data = _columns(fx)
    with pytest.warns(HgamRankDeficiencyWarning):
        fit = gam(F_START, data, "poisson", method="REML")
    assert len(starts) == 1
    np.testing.assert_allclose(starts[0], fx["start"], rtol=1e-8)

    assert fit.coef_full.size == fx["n_coef"]
    assert fit.coef_full.size - len(fit.pivoted_columns) == fx["rank"]
    _hold_fit(fit, data, fx, margin, "Start of a rank-deficient REML gam (77a)", name)
    # The redundant direction is linear in x, shared by s(x) and its by copies: their edf is gated on the sum.
    _hold_edf(fit, fx, shared=("s(x)", "s(x):fNS", "s(x):fS"))


def test_ti_on_a_grid_with_gaps_keeps_its_columns_as_mgcv_does(load_fixture, margin) -> None:
    name = "gam_poisson_ti_gaps_reml"
    fx = load_fixture(name)
    # The design tells the two rules apart.
    assert fx["deleted"] == []
    assert len(fx["deleted_without_penalties"]) > 0
    data = _columns(fx)
    with warnings.catch_warnings():
        warnings.simplefilter("error", HgamRankDeficiencyWarning)
        fit = gam(F_GAPS, data, "poisson", method="REML")
    assert all(state.deleted == () for state in fit.term_states)
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    _hold_fit(fit, data, fx, margin, "ti on a grid with gaps (77b)", name)
    _hold_edf(fit, fx)


@pytest.mark.parametrize("case", [0, 1, 2])
def test_gam_side_deletes_the_column_mgcv_deletes(load_fixture, margin, starts, case: int) -> None:
    name = "gam_poisson_ti_cross_reml"
    fx = load_fixture(name)["cases"][case]
    data = _columns(fx)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = gam(CROSS[case], data, "poisson", method="REML")
    # Only the factor by leaves a redundant direction in the design once the column is gone.
    assert any(issubclass(w.category, HgamRankDeficiencyWarning) for w in caught) == (case == 2)
    assert [c + 1 for state in fit.term_states for c in state.deleted] == fx["deleted"]
    assert [state.term.basis for state in fit.term_states if state.deleted] == ["ti"]
    assert fit.coef_full.size == fx["n_coef"] == len(fit.coefficient_names)
    assert fit.coef_full.size - len(fit.pivoted_columns) == fx["rank"]
    np.testing.assert_allclose(starts[0], fx["start"], rtol=1e-8)
    _hold_fit(fit, data, fx, margin, "A ti column deleted by gam.side (77c)", name)
    _hold_edf(fit, fx, shared=("s(x)", "s(x):ga", "s(x):gb") if case == 2 else ())


def test_a_t2_column_to_delete_is_refused(load_fixture, monkeypatch) -> None:
    """``gam()`` refuses a t2 beside another smooth of its covariates before ``gam_side`` sees it. Behind
    that, ``gam_side`` refuses the deletion rather than fit a model mgcv does not."""
    monkeypatch.setattr(api, "_refuse_t2", lambda call, parsed: None)
    data = _columns(load_fixture("gam_poisson_ti_cross_reml")["cases"][0])
    formula = 'y ~ s(x, bs="cr", k=6) + s(z, bs="cr", k=6) + t2(x, z, bs="cr", k=c(5, 5))'
    with pytest.raises(HgamNotImplementedError, match=r"gam\.side \(mgcv\.r\) deletes"):
        gam(formula, data, "poisson", method="REML")
