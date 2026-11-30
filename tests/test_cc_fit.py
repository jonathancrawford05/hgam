"""The cyclic cubic regression spline, ``s(x, bs="cc")``, held to mgcv (``make_fixtures.R`` section 35).

mgcv counterpart: ``smooth.construct.cc.smooth.spec``, ``place.knots``, ``cwrap`` and
``Predict.matrix.cyclic.smooth`` (smooth.r), mgcv 1.9-4: k knots evenly through the sorted unique x, the
``getBD`` band matrices with ``BD = solve(B, D)``, the penalty ``t(D) %*% BD``, k - 1 columns; then
``smoothCon``'s ``scale.penalty`` and ``colMeans`` constraint. hgam: :mod:`hgam.engine.gam_basis_cc`, through
``TermSpec(basis="cc")``.

There is no eigen step, so the basis is compared element-wise at the deterministic gate (1e-8 relative). Fits
are gated as ``docs/PRIORITIES.md`` says: structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or
1%, whichever is larger; se of eta 1% relative, on the data and on new data (x outside the knots included,
where prediction wraps).

``bam(method="fREML", discrete=TRUE)`` (35d, 35e with ``select=TRUE``): ``discrete.mf`` bins x as one group
and ``gam.setup`` builds the basis on the padded frame ``mf0``: ``place.knots`` over its unique values, and
the scaling and constraint over its rows (:func:`hgam.engine.gam_term_build.cc_term_basis`). The knots and the
absorbed constraint are deterministic pieces (1e-8). As for ps, the knots are the same over ``mf0`` and over
the data rows (``place.knots`` sees the same unique values); the constraint is what holds the frame: taken
over the data rows it misses mgcv's ``colMeans`` direction by 1.8e-2."""

import numpy as np
import pytest

from hgam.engine.gam_basis_cc import cc_basis, cc_predict_design
from hgam.engine.gam_basis_cr import absorb_sum_to_zero_constraint, sum_to_zero_null_space
from hgam.engine.gam_term_spec import TermSpec
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
BINOMIAL = 'binomial(link="cloglog")'
CASES = {
    # 35b: p ~ s(x, bs="cc") + s(z, bs="cr", k=6), REML gam.
    "gam_binomial_cloglog_cc_reml": False,
    # 35c: 35b with select=TRUE (the cc term is full rank after its constraint, so it gains no penalty).
    "gam_binomial_cloglog_cc_select_reml": True,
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


def test_cc_basis_matches_smoothcon(load_fixture, margin) -> None:
    """35a: place.knots, BD, the unconstrained design and scaled penalty, the absorbed design and penalty, and
    ``PredictMat`` at points inside and outside the knots (wrapped by ``cwrap``), element-wise."""
    name = "smoothcon_cc_k10"
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    design, s, knots, bd = cc_basis(x, fx["k"])
    design_c, s_c = absorb_sum_to_zero_constraint(design, s)
    pred = cc_predict_design(np.asarray(fx["x_pred"], dtype=np.float64), knots, bd) @ sum_to_zero_null_space(
        design
    )

    errors = {
        "knots": _rel(knots, np.asarray(fx["knots"], dtype=np.float64)),
        "BD": _rel(bd, np.asarray(fx["BD"], dtype=np.float64)),
        "X unconstrained": _rel(design, np.asarray(fx["X_raw"], dtype=np.float64)),
        "S unconstrained": _rel(s, np.asarray(fx["S_raw"], dtype=np.float64)),
        "X absorbed": _rel(design_c, np.asarray(fx["X"], dtype=np.float64)),
        "S absorbed": _rel(s_c, np.asarray(fx["S"], dtype=np.float64)),
        "PredictMat (wrapped outside the knots)": _rel(pred, np.asarray(fx["X_pred"], dtype=np.float64)),
    }
    for quantity, err in errors.items():
        margin("cc basis (35a)", quantity + ", rel", err, "1e-8 relative", name)
    for quantity, err in errors.items():
        assert err < DETERMINISTIC_RTOL, quantity
    assert design.shape == (x.size, fx["k"] - 1)
    assert design_c.shape == (x.size, fx["k"] - 2)
    assert np.linalg.matrix_rank(s_c) == fx["rank"] == fx["k"] - 2
    assert fx["null_space_dim"] == 0


@pytest.mark.parametrize("name", list(CASES))
def test_cc_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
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

    margin("cc fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("cc fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("cc fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("cc predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("cc predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("cc fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


DISCRETE_CASES = {
    # 35d: 35b as bam(method="fREML", discrete=TRUE).
    "bam_discrete_binomial_cloglog_cc": False,
    # 35e: 35d with select=TRUE.
    "bam_discrete_binomial_cloglog_cc_select": True,
}


@pytest.mark.parametrize("name", list(DISCRETE_CASES))
def test_discrete_cc_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(
        fx["formula"].replace("'", '"'),
        data,
        BINOMIAL,
        weights="n",
        method="fREML",
        discrete=True,
        select=DISCRETE_CASES[name],
    )
    assert fit.converged
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert not fit.pivoted_columns
    assert list(fit.coefficient_names) == fx["coef_names"]
    assert len(fit.lambda_) == len(fx["sp"]) == fx["n_penalties"]

    state = next(s for s in fit.term_states if s.term.basis == "cc")
    knots_err = _rel(
        np.asarray(state.knots[0], dtype=np.float64), np.asarray(fx["cc_knots"], dtype=np.float64)
    )
    # The fit's absorbed null space Z satisfies mgcv's unit constraint C (qr.Q of smooth$qrc): C Z = 0.
    cons_err = float(np.max(np.abs(np.asarray(fx["cc_constraint"], dtype=np.float64) @ state.constraint[0])))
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

    margin("cc discrete frame", "knots, max rel", knots_err, "1e-8 rel", name)
    margin("cc discrete frame", "C Z, max abs", cons_err, "1e-8", name)
    margin("cc discrete", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("cc discrete", "se, max rel", se_err, "1e-2 rel", name)
    margin("cc discrete", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("cc discrete predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("cc discrete predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("cc discrete", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert knots_err < DETERMINISTIC_RTOL
    assert cons_err < DETERMINISTIC_RTOL
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def _toy() -> dict[str, np.ndarray]:
    rng = np.random.default_rng(35)
    x = rng.uniform(0.0, 1.0, 200)
    return {"x": x, "z": rng.uniform(0.5, 2.0, 200), "y": np.sin(6.0 * x) + rng.normal(0.0, 0.1, 200)}


def test_cc_refusals_name_what_is_missing() -> None:
    """Not measured, so refused by name: supplied knots and k below 4. (``bam(discrete=True)`` is held to
    section 35d/35e by ``test_discrete_cc_meets_the_gates``; ``by=`` to section 45 by
    ``tests/test_cc_by.py``.)"""
    data = _toy()
    with pytest.raises(HgamNotImplementedError, match="knots="):
        gam('y ~ s(x, bs="cc")', data, "gaussian", method="REML", knots={"x": [0.0, 1.0]})
    with pytest.raises(HgamNotImplementedError, match="knots="):
        gam('y ~ s(x, bs="cc", by=z)', data, "gaussian", method="REML", knots={"x": [0.0, 1.0]})
    with pytest.raises(HgamNotImplementedError, match="bs='cc'"):
        TermSpec(label="s(x)", variables=("x",), basis="cc", k=(10,), knots=(("x", (0.0, 1.0)),))
    with pytest.raises(HgamValidationError, match="k >= 4"):
        gam('y ~ s(x, bs="cc", k=3)', data, "gaussian", method="REML")
