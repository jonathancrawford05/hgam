"""A discrete ``bam`` whose ``X'WX + S`` is singular, held to mgcv (section 81).

hgam 0.6.2 and earlier fitted the model, then solved with ``X'WX + S`` once more for the edf per term. That
stopped with numpy's ``Singular matrix``, or gave noise where the matrix is singular to rounding only."""

import warnings

import numpy as np
import pytest

from hgam import bam
from hgam.errors import HgamComputationError

LEVEL = "bam_discrete_zero_weight_level"


def _data(fx: dict) -> dict[str, np.ndarray]:
    return {
        k: np.array([row[k] for row in fx["data"]], dtype=None if k in "gh" else np.float64)
        for k in fx["data"][0]
    }


@pytest.mark.parametrize("case", range(9))
def test_a_factor_level_of_weight_zero(load_fixture, margin, case: int) -> None:
    """Weight 0 on a level, on the reference level, and on the reference levels of two factors.

    Rows of weight 0 are left out of eta and se: which free coefficient is dropped is a tie, and so is their
    prediction."""
    fx = load_fixture(LEVEL)["cases"][case]
    data = _data(fx)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        fit = bam(
            fx["formula"].replace("'", '"'), data, fx["family"], weights="w", method="fREML", discrete=True
        )
        eta, se = fit.predict(data, se_fit=True)
    assert fit.converged
    used = data["w"] > 0
    eta_diff = float(np.max(np.abs(eta - np.asarray(fx["eta"]))[used]))
    se_diff = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)[used]))
    edf_diff = abs(fit.edf_per_term["s(x)"] - fx["edf_smooth"])
    margin("A factor level of weight zero (81)", "eta, max abs", eta_diff, "1e-3", LEVEL)
    margin("A factor level of weight zero (81)", "se, max relative", se_diff, "1e-2", LEVEL)
    margin("A factor level of weight zero (81)", "edf of s(x), abs", edf_diff, "0.05 or 1%", LEVEL)
    assert eta_diff < 1e-3
    assert se_diff < 1e-2
    assert edf_diff <= 0.05
    assert abs(fit.edf_total - fx["edf_total"]) <= 0.05
    for factor in set(fit.edf_per_term) - {"s(x)"}:  # 1 for each coefficient kept, 0 for one dropped
        edf = fit.edf_per_term[factor]
        # a zero row in X'WX can only be dropped itself; elsewhere the intercept may be dropped instead
        kept = (1.0,) if fx["zero"] == "c" else (1.0, 2.0)
        assert min(abs(edf - k) for k in kept) < 1e-6, factor


def test_a_smooth_of_rows_of_weight_zero_is_refused(load_fixture) -> None:
    """One smooth per level, and nothing to fit the third to. mgcv 1.9-1 stops too for gaussian and
    quasi-Poisson data, and returns a Poisson fit with every smoothing parameter still at its start."""
    fx = load_fixture(LEVEL)["cases"][0]
    with pytest.raises(HgamComputationError, match=r"\['s\(x\):gc'\] is zero.*weight zero"):
        bam(
            'y ~ g + s(x, bs="cr", k=6, by=g)',
            _data(fx),
            "gaussian",
            weights="w",
            method="fREML",
            discrete=True,
        )
