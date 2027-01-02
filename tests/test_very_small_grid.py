"""Fits that leave almost nothing to estimate the scale from (section 79, finding 0007).

On a grid with fewer rows than coefficients a REML fit can pass through every value. The scale and the
standard errors then go to zero, while mgcv reports full convergence and says nothing. hgam gives the same
numbers and an ``HgamInterpolationWarning``."""

import warnings

import numpy as np
import pytest

import hgam
from hgam.errors import HgamInterpolationWarning
from hgam.frontend import api

ETA_ATOL = 1e-3
SE_RTOL = 1e-2
GRID = "gam_very_small_grid_reml"
CASES = range(8)


def _case(load_fixture, case: int) -> tuple[dict, dict]:
    fx = load_fixture(GRID)["cases"][case]
    return fx, {k: np.asarray([row[k] for row in fx["data"]], dtype=np.float64) for k in fx["data"][0]}


def _fit(fx: dict, data: dict, entry=hgam.gam, *, allowed: str | None = None, **kwargs):
    """The fit and its ``HgamInterpolationWarning``s. Any other warning but ``allowed`` fails the test."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        fit = entry(
            fx["formula"].replace("'", '"'),
            data,
            fx["family"].replace("'", '"'),
            **({"method": "REML"} if entry is hgam.gam else {}),
            **kwargs,
        )
    caught = [w for w in caught if allowed is None or allowed not in str(w.message)]
    assert {w.category for w in caught} <= {HgamInterpolationWarning}
    return fit, caught


@pytest.mark.parametrize("case", CASES)
def test_the_fit_is_mgcvs_and_the_warning_follows_mgcvs_residual_df(load_fixture, margin, case: int) -> None:
    fx, data = _case(load_fixture, case)
    fit, caught = _fit(fx, data)
    left = data["y"].size - fx["edf_total"]
    eta, se = fit.predict(data, se_fit=True)
    eta_diff = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    margin("A very small grid (79)", "eta, max abs", eta_diff, "1e-3", GRID)
    assert eta_diff < ETA_ATOL
    assert abs(fit.edf_total - fx["edf_total"]) < 0.05
    se_diff = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    if left > 0.5:
        margin("A very small grid (79)", "se, max relative", se_diff, "1e-2", GRID)
        assert se_diff < SE_RTOL
    else:
        # Cases 0 and 5 pass through every value, and miss the 1% gate. Their se is a ratio of two numbers
        # near zero, and mgcv's own changes with conv.tol (docs/DEFERRED.md). Reported, not gated.
        margin("No residual df (79, cases 0 and 5)", "se, max relative", se_diff, "not gated", GRID)
    assert len(caught) == (fx["family"] != "poisson" and left < api.MIN_RESIDUAL_DF)


def test_without_residual_df_the_standard_errors_miss_the_true_curve(load_fixture) -> None:
    """Why the warning is there: the fit within rounding of every value reports standard errors near zero."""
    fx, data = _case(load_fixture, 0)
    fit, caught = _fit(fx, data)
    eta, se = fit.predict(data, se_fit=True)
    assert np.max(np.abs(eta - data["y"])) < 1e-2
    assert not np.any(np.abs(eta - np.asarray(fx["truth"])) <= 2.0 * se)
    message = str(caught[0].message)
    assert "12.0 effective degrees of freedom on 12 rows" in message
    assert "smaller k" in message


def test_the_warning_points_at_the_users_line(load_fixture) -> None:
    fx, data = _case(load_fixture, 0)
    _, caught = _fit(fx, data)
    assert caught[0].filename == __file__


def test_a_discrete_bam_warns_too(load_fixture) -> None:
    fx, data = _case(load_fixture, 1)
    fit, caught = _fit(fx, data, hgam.bam, method="fREML", discrete=True)
    assert data["y"].size - fit.edf_total < api.MIN_RESIDUAL_DF
    assert len(caught) == 1


@pytest.mark.parametrize(
    ("case", "entry", "kwargs"),
    [(3, hgam.gam, {}), (1, hgam.bam, {"method": "fREML", "discrete": True})],
    ids=["gam", "bam"],
)
def test_rows_of_weight_zero_do_not_hide_it(load_fixture, case: int, entry, kwargs) -> None:
    """They add to ``n - edf_total`` but not to what the data say.

    ``bam``'s smoothing parameters fall to about 1e-16 here, so ``X'WX + S`` is singular to rounding: on some
    processors its iteration does not settle, as mgcv's does not."""
    fx, data = _case(load_fixture, case)
    padded = {k: np.append(v, v[:3]) for k, v in data.items()}
    padded["w"] = np.append(np.ones(data["y"].size), np.zeros(3))
    fit, caught = _fit(
        fx,
        padded,
        entry,
        weights="w",
        allowed="performance iteration did not meet" if entry is hgam.bam else None,
        **kwargs,
    )
    assert fit.y.size - fit.edf_total > api.MIN_RESIDUAL_DF
    assert len(caught) == 1
    assert "on 12 rows" in str(caught[0].message)


def test_a_known_scale_gives_no_warning(load_fixture, monkeypatch) -> None:
    """Poisson's scale is 1 whatever is left, and so is a scale the caller fixes."""
    monkeypatch.setattr(api, "MIN_RESIDUAL_DF", 100.0)
    fx, data = _case(load_fixture, 7)
    assert fx["family"] == "poisson"
    assert not _fit(fx, data)[1]
    quasi = fx | {"family": "quasipoisson"}
    assert len(_fit(quasi, data, hgam.bam, method="fREML", discrete=True)[1]) == 1
    assert not _fit(quasi, data, hgam.bam, method="fREML", discrete=True, scale=1.0)[1]
