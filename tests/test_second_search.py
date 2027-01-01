"""Very small grids on which the REML search ends at its lower bound, held to mgcv (section 80).

The score keeps falling towards a fit through every value there, and has a proper minimum too. hgam 0.6.0
found the minimum because its search stopped at log10(lambda) = -2. 0.6.1 went past it and raised an error."""

import warnings
from dataclasses import replace

import numpy as np
import pytest
from threadpoolctl import threadpool_limits

from hgam import gam
from hgam.engine import gam_model
from hgam.engine.gam_reml_newton import STEP_FAILURE_WARNING
from hgam.errors import HgamComputationError

ETA_ATOL = 1e-3
SE_RTOL = 1e-2
GRIDS = "gam_small_grid_second_search_reml"


@pytest.fixture(autouse=True)
def _one_blas_thread():
    """These searches are thousands of small matrix products, many times slower on several BLAS threads."""
    with threadpool_limits(limits=1):
        yield


def _columns(fx: dict) -> dict[str, np.ndarray]:
    columns = {k: [row[k] for row in fx["data"]] for k in fx["data"][0]}
    return {k: np.asarray(v) if k == "yf" else np.asarray(v, dtype=np.float64) for k, v in columns.items()}


def _fit(fx: dict):
    data = _columns(fx)
    return gam(fx["formula"].replace("'", '"'), data, fx["family"], method="REML"), data


@pytest.mark.parametrize("case", range(5))
def test_the_fit_is_the_minimum_mgcv_finds(load_fixture, margin, case: int) -> None:
    """On the 16-row grid (case 0) the score is so flat at its minimum that rounding stops the search's last
    steps on some processors, up to 1.4e-3 from mgcv on eta. Such a fit comes with mgcv's step-failure
    warning, and is held to 1% of mgcv's standard error in place of 1e-3. Without the warning all five are
    held to the usual gate."""
    fx = load_fixture(GRIDS)["cases"][case]
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit, data = _fit(fx)
    messages = [str(w.message) for w in caught]
    stopped_short = case == 0 and messages == [STEP_FAILURE_WARNING]
    assert stopped_short or not messages
    assert fit.converged
    assert list(fit.smooth_labels) == fx["labels"]
    assert fit.coef_full.size == fx["n_coef"]
    eta, se = fit.predict(data, se_fit=True)
    eta_diff = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_diff = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    margin("A second search (80)", "eta, max abs", eta_diff, "1e-3", GRIDS)
    margin("A second search (80)", "se, max relative", se_diff, "1e-2", GRIDS)
    if stopped_short:
        assert np.all(np.abs(eta - np.asarray(fx["eta"])) < 0.01 * np.asarray(fx["se"]))
    else:
        assert eta_diff < ETA_ATOL
    assert se_diff < SE_RTOL
    for label, ref in zip(fx["labels"], fx["edf"], strict=True):
        margin(
            "A second search (80)",
            "edf per term, abs",
            abs(fit.edf_per_term[label] - ref),
            "0.05 or 1%",
            GRIDS,
        )
        assert abs(fit.edf_per_term[label] - ref) <= max(0.05, 0.01 * abs(ref)), label


def _count_searches(monkeypatch) -> list[tuple[float, float]]:
    seen: list[tuple[float, float]] = []
    search = gam_model.newton_select_lambdas

    def counted(*args, **kwargs):
        seen.append(kwargs["bounds"])
        return search(*args, **kwargs)

    monkeypatch.setattr(gam_model, "newton_select_lambdas", counted)
    return seen


def test_a_fit_that_works_is_searched_once(load_fixture, monkeypatch) -> None:
    """Section 78b's third case: its smoothing parameter of 7e-6 is below the second domain."""
    seen = _count_searches(monkeypatch)
    fx = load_fixture("gam_poisson_two_lines_reml")["cases"][2]
    fit, _ = _fit(fx)
    assert seen == [gam_model.NEWTON_LOG10_BOUNDS]
    assert fit.log_lambda.min() < gam_model.NEWTON_SECOND_LOG10_BOUNDS[0]


def test_without_a_proper_minimum_the_fit_is_still_refused(monkeypatch) -> None:
    """One value above zero and the rest at zero: only a curve through them all will do, so the second search
    ends at its own lower bound and the first one's error stands."""
    seen = _count_searches(monkeypatch)
    data = {"x": np.array([2.3, 8.6, 14.9, 15.3, 19.0, 19.5]), "y": np.array([0.0, 0.0, 0.0, 4.0, 0.0, 0.0])}
    with pytest.raises(HgamComputationError, match=r"LOWER bound\) of \(-8\.0, 12\.0\).*smaller k"):
        gam('y ~ s(x, bs="cr", k=6)', data, "quasipoisson", method="REML")
    assert seen == [gam_model.NEWTON_LOG10_BOUNDS, gam_model.NEWTON_SECOND_LOG10_BOUNDS]


def test_a_step_failure_in_the_second_search_is_warned_about(load_fixture, monkeypatch) -> None:
    """mgcv's rule: the fit is returned, with the warning."""
    search = gam_model.newton_select_lambdas

    def stopped(*args, **kwargs):
        found = search(*args, **kwargs)
        second = kwargs["bounds"] == gam_model.NEWTON_SECOND_LOG10_BOUNDS
        return replace(found, message="step failed") if second else found

    monkeypatch.setattr(gam_model, "newton_select_lambdas", stopped)
    fx = load_fixture(GRIDS)["cases"][2]
    with pytest.warns(UserWarning, match="step failure"):
        fit, data = _fit(fx)
    assert np.max(np.abs(fit.predict(data) - np.asarray(fx["eta"]))) < ETA_ATOL


def test_bounds_the_caller_gives_are_kept(load_fixture, monkeypatch) -> None:
    fx = load_fixture(GRIDS)["cases"][2]
    fit, data = _fit(fx)
    data["yf"] = np.unique(data["yf"], return_inverse=True)[1]  # the engine reads a factor's codes
    seen = _count_searches(monkeypatch)
    with pytest.raises(HgamComputationError, match="LOWER bound"):
        gam_model.fit_engine_gam(fit.model, data, data["y"], bounds=(-8.0, 12.0))
    assert seen == [(-8.0, 12.0)]
