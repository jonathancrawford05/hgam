"""``predict`` from a ``discrete=True`` fit through ``newdata``'s compact design (0.2 slice 4, step 2).

mgcv counterpart: ``predict.bamd`` (bam.r), mgcv 1.9-4: ``discrete.mf`` on ``newdata``, the marginal matrices
from each smooth's ``PredictMat``, then ``Xbd`` for eta and ``diagXVXd(Vp)^0.5`` for se. The key results
against mgcv stay with the fixtures that already held the dense route: ``tests/test_predict_bam.py``
(section 15a / 15b, eta 1e-3 absolute, se 1% relative) and the discrete fixtures' predictions in
``tests/test_bam_discrete_fixtures.py``, which now run this path. Here the compact route is held to hgam's
dense route at the same binned rows (a check between two hgam routes, not parity evidence), and shown to
form no ``n x p`` matrix.
"""

import numpy as np
import pytest
from test_bam_discrete_fixtures import F_SZ, _columns
from test_predict_bam import HGAM_FORMULA, _load
from test_predict_bam import _columns as _rows

import hgam
import hgam.engine.gam_model as gam_model
from hgam.engine.gam_model import EngineGAMFit
from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import GamFit, gam
from hgam.frontend.discrete import discretise_frame
from hgam.frontend.discrete_design import predict_compact_design, predict_compact_ported, predict_index

ROUTE = 1e-12


@pytest.fixture(scope="module")
def exit_fit() -> GamFit:
    ref = _load("bam_discrete_exit_formula")
    return hgam.bam(
        HGAM_FORMULA,
        data=_rows(ref["data"], skip=("p",)),
        family="binomial",
        link="cloglog",
        weights="ExposCnt",
        knots=ref["knots"],
        discrete=True,
        select=True,
    )


def _dense(fit: GamFit, newdata: dict, type: str = "link") -> tuple[np.ndarray, np.ndarray]:
    """The dense route: the model matrix at ``discretise_frame``'s binned rows."""
    return EngineGAMFit.predict(fit, discretise_frame(fit.model, fit.encode(newdata)), type, se_fit=True)


@pytest.mark.parametrize("case", ["a", "b"])
@pytest.mark.parametrize("type", ["link", "response"])
def test_the_exit_fit_predicts_through_the_compact_design(exit_fit, case, type, margin):
    """No n x p matrix (``predict_design`` is never called), and the dense route's eta and se to rounding."""
    newdata = _rows(_load(f"bam_discrete_exit_predict_{case}")["newdata"])
    assert predict_compact_ported(exit_fit.model)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(gam_model, "predict_design", lambda *a, **k: pytest.fail("dense design formed"))
        fit, se = exit_fit.predict(newdata, type, se_fit=True)
        fit_only = exit_fit.predict(newdata, type)
    np.testing.assert_array_equal(fit, fit_only)
    fit0, se0 = _dense(exit_fit, newdata, type)
    name = f"bam_discrete_exit_predict_{case}"
    diff = float(np.max(np.abs(fit / fit0 - 1)))
    margin("predict.bamd", f"{type} fit, compact vs dense, max rel", diff, "rounding", name)
    assert diff < ROUTE
    diff = float(np.max(np.abs(se / se0 - 1)))
    margin("predict.bamd", f"{type} se, compact vs dense, max rel", diff, "rounding", name)
    assert diff < 1e-11


def test_predict_index_bins_as_discretise_frame(exit_fit):
    """Each data row's value through ``k`` is ``discretise_frame``'s; 15a is binned, so the index is not
    the identity."""
    data = exit_fit.encode(_rows(_load("bam_discrete_exit_predict_a")["newdata"]))
    index = predict_index(exit_fit.model, data)
    binned = discretise_frame(exit_fit.model, data)
    assert index.nr["AttdAge"] < data["AttdAge"].size
    for name, column in index.column_of.items():
        if name == "(Intercept)":
            continue
        np.testing.assert_array_equal(index.mf0[name][index.k[:, column]], binned[name])


def test_a_pivoted_fit_predicts_with_drop(load_fixture):
    """``f + s(x) + s(f, x, bs="sz")`` without ``select`` drops columns (``dinfo$drop``): the compact route
    pads ``Vp`` and skips those coefficients as ``Xbd`` / ``diagXVXd`` do, and gives the dense route."""
    fx = load_fixture("bam_discrete_binomial_cloglog_f_sz_select")
    with pytest.warns(hgam.errors.HgamRankDeficiencyWarning):
        fit = gam(
            F_SZ,
            _columns(fx),
            'binomial(link="cloglog")',
            weights=fx.get("weights", "n"),
            method="fREML",
            discrete=True,
            knots=fx.get("knots"),
        )
    assert fit.pivoted_columns
    newdata = _columns(fx)
    design = predict_compact_design(
        fit.model, fit.term_states, fit.encode(newdata), drop=np.asarray(fit.pivoted_columns)
    )
    assert design.width == fit.coef.size
    eta, se = fit.predict(newdata, se_fit=True)
    eta0, se0 = _dense(fit, newdata)
    assert float(np.max(np.abs(eta - eta0))) < ROUTE * max(1.0, float(np.max(np.abs(eta0))))
    np.testing.assert_allclose(se, se0, rtol=1e-11)
    np.testing.assert_allclose(eta, fit.eta, rtol=0, atol=1e-10)


def test_a_term_compact_design_does_not_port_keeps_the_dense_route():
    """``s(x, bs="tp")`` is not in ``compact_design``: ``predict`` takes the model matrix as before."""
    rng = np.random.default_rng(4)
    x = rng.uniform(0, 1, 300)
    data = {"x": x, "y": np.sin(6 * x) + rng.normal(0, 0.3, 300)}
    fit = gam("y ~ s(x, bs='tp', k=6)", data, "gaussian", method="fREML", discrete=True)
    assert not predict_compact_ported(fit.model)
    eta = fit.predict({"x": x[:20]})
    np.testing.assert_allclose(eta, fit.eta[:20], rtol=0, atol=1e-10)


def test_an_unseen_factor_level_is_refused_on_the_compact_route(exit_fit):
    data = exit_fit.encode(_rows(_load("bam_discrete_exit_predict_b")["newdata"]))
    data["Smoke"] = data["Smoke"].copy()
    data["Smoke"][0] = 7
    with pytest.raises(HgamNotImplementedError, match="unseen level"):
        exit_fit.predict(data, encoded=True)
