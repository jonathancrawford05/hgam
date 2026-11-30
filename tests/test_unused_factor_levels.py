"""A factor with stated levels that have no rows, held to mgcv (``make_fixtures.R`` section 49).

mgcv counterpart: ``gam`` (mgcv.r) and ``bam`` (bam.r), mgcv 1.9-4, build their model frame with
``model.frame(..., drop.unused.levels = TRUE)``, so a stated level with no data is dropped before the
coding: the reference level is the first stated level that has data, and a factor-``by`` smooth has no
copy for an empty level. hgam: ``_factor_coding`` in :mod:`hgam.frontend.api`.

Section 49: section 31's frame with ``g`` stated as levels ``("e", "a", "b", "c", "d")``, where ``"e"`` and
``"d"`` have no rows; ``p ~ g + s(x, by=g, bs="cr", k=6)`` as a REML gam and a discrete bam.

Gates (``docs/PRIORITIES.md``): structure exact (labels, coefficient count, full rank, names, number of sp);
eta 1e-3 absolute; se of eta 1% relative; per-term edf 0.05 absolute or 1%, whichever is larger; the same on
new data.
"""

import numpy as np
import pytest

from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import Factor, gam

FAMILY = 'binomial(link="cloglog")'
CASES = {
    "gam_binomial_cloglog_unused_levels_reml": {"method": "REML"},
    "bam_discrete_binomial_cloglog_unused_levels": {"method": "fREML", "discrete": True},
}


def _columns(rows: list[dict], levels: list[str]) -> dict[str, object]:
    out: dict[str, object] = {}
    for name in rows[0]:
        values = [r[name] for r in rows]
        if name == "g":
            out[name] = Factor(values, levels)
        else:
            out[name] = np.asarray(values, dtype=np.float64)
    return out


def _fit(fx: dict, case: dict):
    data = _columns(fx["data"], fx["levels_in"])
    return gam(fx["formula"].replace("'", '"'), data, FAMILY, weights="n", **case), data


@pytest.mark.parametrize("name", list(CASES))
def test_unused_levels_are_dropped_as_mgcv_does(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    fit, data = _fit(fx, CASES[name])
    assert fit.converged
    assert fit.factor_levels["g"] == tuple(fx["xlevels"])
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert not fit.pivoted_columns
    assert list(fit.coefficient_names) == fx["coef_names"]
    assert len(fit.lambda_) == len(fx["sp"])

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"], fx["levels_in"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))

    margin("unused levels", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("unused levels", "se, max rel", se_err, "1e-2 rel", name)
    margin("unused levels", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("unused levels predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("unused levels predict", "se, max rel", se_new_err, "1e-2 rel", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def test_a_dropped_level_at_predict_is_refused(load_fixture) -> None:
    """A level dropped at fit time is a level the fit did not see: mgcv's predict.gam warns and makes it
    NA, which is not ported, so it is refused by name, as any unseen level is."""
    fx = load_fixture("gam_binomial_cloglog_unused_levels_reml")
    fit, _ = _fit(fx, CASES["gam_binomial_cloglog_unused_levels_reml"])
    new = _columns(fx["newdata"], fx["levels_in"])
    values = list(new["g"].values)  # type: ignore[attr-defined]
    values[0] = "d"
    new["g"] = Factor(values, fx["levels_in"])
    with pytest.raises(HgamNotImplementedError, match="'d'"):
        fit.predict(new)


def test_a_value_outside_the_stated_levels_is_still_refused() -> None:
    rng = np.random.default_rng(49)
    x = rng.uniform(0, 1, 200)
    g = Factor(list(rng.choice(["a", "b", "z"], size=200)), ("a", "b", "c"))
    y = x + rng.normal(0, 0.1, 200)
    with pytest.raises(HgamValidationError, match="'z'"):
        gam("y ~ g + s(x)", {"x": x, "y": y, "g": g}, "gaussian", method="REML")


def test_one_used_level_is_refused_after_dropping() -> None:
    rng = np.random.default_rng(49)
    x = rng.uniform(0, 1, 200)
    g = Factor(["a"] * 200, ("a", "b"))
    y = x + rng.normal(0, 0.1, 200)
    with pytest.raises(HgamValidationError, match="1 level"):
        gam("y ~ g + s(x)", {"x": x, "y": y, "g": g}, "gaussian", method="REML")
