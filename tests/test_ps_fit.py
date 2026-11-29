"""The P-spline, ``s(x, bs="ps")``, held to mgcv (``make_fixtures.R`` section 34).

mgcv counterpart: ``smooth.construct.ps.smooth.spec`` and ``Predict.matrix.pspline.smooth`` (smooth.r), mgcv
1.9-4, at the default ``m = c(2, 2)``: cubic B-splines on evenly spaced knots over the data range widened by
0.1% each side, the second-difference penalty, then ``smoothCon``'s ``scale.penalty`` and ``colMeans``
constraint. hgam: :mod:`hgam.engine.gam_basis_ps`, through ``TermSpec(basis="ps")``.

There is no eigen step, so the basis is compared element-wise at the deterministic gate (1e-8 relative). Fits
are gated as ``docs/PRIORITIES.md`` says: structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or
1%, whichever is larger; se of eta 1% relative, on the data and on new data (x outside the inner knots
included)."""

import numpy as np
import pytest

from hgam.engine.gam_basis_cr import absorb_sum_to_zero_constraint, sum_to_zero_null_space
from hgam.engine.gam_basis_ps import ps_basis, ps_predict_design
from hgam.engine.gam_term_spec import TermSpec
from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
BINOMIAL = 'binomial(link="cloglog")'
CASES = {
    # 34b: p ~ s(x, bs="ps") + s(z, bs="cr", k=6), REML gam.
    "gam_binomial_cloglog_ps_reml": False,
    # 34c: 34b with select=TRUE.
    "gam_binomial_cloglog_ps_select_reml": True,
}


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.asarray([r[name] for r in rows], dtype=np.float64) for name in rows[0]}


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def _fit(fx: dict, select: bool):
    return gam(
        fx["formula"].replace("'", '"'),
        _columns(fx["data"]),
        BINOMIAL,
        weights="n",
        method="REML",
        select=select,
    )


def test_ps_basis_matches_smoothcon(load_fixture, margin) -> None:
    """34a: knots, the unconstrained design and scaled penalty, the absorbed design and penalty, and
    ``PredictMat`` at points inside and outside the inner knot range, element-wise."""
    name = "smoothcon_ps_k10"
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    design, s, knots = ps_basis(x, fx["k"])
    design_c, s_c = absorb_sum_to_zero_constraint(design, s)
    pred = ps_predict_design(np.asarray(fx["x_pred"], dtype=np.float64), knots) @ sum_to_zero_null_space(
        design
    )

    errors = {
        "knots": _rel(knots, np.asarray(fx["knots"], dtype=np.float64)),
        "X unconstrained": _rel(design, np.asarray(fx["X_raw"], dtype=np.float64)),
        "S unconstrained": _rel(s, np.asarray(fx["S_raw"], dtype=np.float64)),
        "X absorbed": _rel(design_c, np.asarray(fx["X"], dtype=np.float64)),
        "S absorbed": _rel(s_c, np.asarray(fx["S"], dtype=np.float64)),
        "PredictMat (outside the knots too)": _rel(pred, np.asarray(fx["X_pred"], dtype=np.float64)),
    }
    for quantity, err in errors.items():
        margin("ps basis (34a)", quantity + ", rel", err, "1e-8 relative", name)
    for quantity, err in errors.items():
        assert err < DETERMINISTIC_RTOL, quantity
    assert design_c.shape == (x.size, fx["k"] - 1)
    assert np.linalg.matrix_rank(s_c) == fx["rank"] == fx["k"] - 2
    assert fx["null_space_dim"] == 1


@pytest.mark.parametrize("name", list(CASES))
def test_ps_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    fit = _fit(fx, CASES[name])
    data = _columns(fx["data"])
    assert fit.converged
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert not fit.pivoted_columns
    assert list(fit.coefficient_names) == fx["coef_names"]
    assert len(fit.lambda_) == len(fx["sp"]) == fx["n_penalties"]

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))
    sp_rel = float(np.max(np.abs(np.asarray(fit.lambda_) / np.asarray(fx["sp"]) - 1.0)))

    margin("ps fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("ps fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("ps fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("ps predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("ps predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("ps fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def _toy() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(34)
    x = rng.uniform(0.0, 1.0, 200)
    return {"x": x, "z": rng.uniform(0.5, 2.0, 200), "y": np.sin(6.0 * x) + rng.normal(0.0, 0.1, 200)}


def test_ps_refusals_name_what_is_missing() -> None:
    """Not measured, so refused by name: ``by=``, supplied knots, ``m=``, and ``bam(discrete=True)``."""
    data = _toy()
    with pytest.raises(HgamNotImplementedError, match="P-spline"):
        gam('y ~ s(x, bs="ps", by=z)', data, "gaussian", method="REML")
    with pytest.raises(HgamNotImplementedError, match="knots="):
        gam('y ~ s(x, bs="ps")', data, "gaussian", method="REML", knots={"x": [0.0, 1.0]})
    with pytest.raises(HgamNotImplementedError, match="m="):
        gam('y ~ s(x, bs="ps", m=3)', data, "gaussian", method="REML")
    with pytest.raises(HgamNotImplementedError, match="discrete"):
        gam('y ~ s(x, bs="ps")', data, "gaussian", method="fREML", discrete=True)
    with pytest.raises(HgamNotImplementedError, match="bs='ps'"):
        TermSpec(label="s(x):z", variables=("x",), basis="ps", k=(10,), by="z")
