"""Supplied knots on the P-spline, ``gam(..., knots={"x": ...})`` with ``s(x, bs="ps")``, held to mgcv
(``make_fixtures.R`` section 47).

mgcv counterpart: the knot branch of ``smooth.construct.ps.smooth.spec`` (smooth.r, mgcv 1.9-4):
``k <- knots[[object$term]]``; two values are a range (it must include the data), widened by 0.1% each side
and spanned by ``nk + 2 * m[1] + 2`` evenly spaced knots; otherwise the vector is used as it is, and a length
other than ``k + 4`` (at ``m = c(2, 2)``) stops. ``smoothCon`` handles ``by=`` after the constructor, so a ps
smooth with a numeric or factor ``by`` takes the same knots (47c). hgam:
:func:`hgam.engine.gam_basis_ps.ps_knots`, through ``ps_basis(knots=)`` and ``ps_term_basis``.

Gates (``docs/PRIORITIES.md``): knots, X and S 1e-8 relative (deterministic pieces); structure exact; eta 1e-3
absolute; se of eta 1% relative; per-term edf 0.05 absolute or 1%, whichever is larger; the same on new data.
The knots each fit used are a deterministic piece (1e-8 against mgcv's ``xp``).
"""

import numpy as np
import pytest

from hgam.engine.gam_basis_cr import absorb_sum_to_zero_constraint
from hgam.engine.gam_basis_ps import ps_basis, ps_knots
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
FAMILY = 'binomial(link="cloglog")'
CASES = {
    # 47a: knots = list(x = c(-0.5, 10.5)), a range wider than the data
    "gam_binomial_cloglog_ps_knots_range_reml": {"method": "REML"},
    "bam_discrete_binomial_cloglog_ps_knots_range": {"method": "fREML", "discrete": True},
    # 47b: a full, uneven vector of k + 4 = 12 knots
    "gam_binomial_cloglog_ps_knots_full_reml": {"method": "REML"},
    "bam_discrete_binomial_cloglog_ps_knots_full": {"method": "fREML", "discrete": True},
}
# 47c: the same knots with by= (section 31's data): p ~ s(x, bs="ps", by=z2, k=8) + s(z, bs="cr", k=6) and
# p ~ g + s(x, bs="ps", by=g, k=8)
for _by in ("numeric", "factor"):
    for _tag in ("range", "full"):
        CASES[f"gam_binomial_cloglog_ps_by_{_by}_knots_{_tag}_reml"] = {"method": "REML"}
        CASES[f"bam_discrete_binomial_cloglog_ps_by_{_by}_knots_{_tag}"] = {
            "method": "fREML",
            "discrete": True,
        }


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in rows[0]:
        values = [r[name] for r in rows]
        out[name] = np.asarray(values) if isinstance(values[0], str) else np.asarray(values, dtype=np.float64)
    return out


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize("tag", ["range", "full"])
def test_ps_basis_at_supplied_knots_matches_smoothcon(tag: str, load_fixture, margin) -> None:
    """47a/47b: smoothCon's knots, absorbed X and S at supplied knots, element-wise."""
    name = f"smoothcon_ps_k8_knots_{tag}"
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    design, s, knots = ps_basis(x, fx["k"], np.asarray(fx["knots_in"], dtype=np.float64))
    design_c, s_c = absorb_sum_to_zero_constraint(design, s)
    errors = {
        "knots": _rel(knots, np.asarray(fx["knots"], dtype=np.float64)),
        "X absorbed": _rel(design_c, np.asarray(fx["X"], dtype=np.float64)),
        "S absorbed": _rel(s_c, np.asarray(fx["S"], dtype=np.float64)),
    }
    for quantity, err in errors.items():
        margin("ps knots basis", quantity + ", rel", err, "1e-8 relative", name)
    for quantity, err in errors.items():
        assert err < DETERMINISTIC_RTOL, quantity


@pytest.mark.parametrize("name", list(CASES))
def test_ps_knots_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(
        fx["formula"].replace("'", '"'), data, FAMILY, weights="n", knots={"x": fx["knots_in"]}, **CASES[name]
    )
    assert fit.converged
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert not fit.pivoted_columns
    assert list(fit.coefficient_names) == fx["coef_names"]
    assert len(fit.lambda_) == len(fx["sp"])
    ps_state = next(st for st in fit.term_states if st.term.basis == "ps")
    knots_err = _rel(np.asarray(ps_state.knots[0]), np.asarray(fx["ps_knots"], dtype=np.float64))

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))

    margin("ps knots", "knots used, rel", knots_err, "1e-8 relative", name)
    margin("ps knots", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("ps knots", "se, max rel", se_err, "1e-2 rel", name)
    margin("ps knots", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("ps knots predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("ps knots predict", "se, max rel", se_new_err, "1e-2 rel", name)
    assert knots_err < DETERMINISTIC_RTOL
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def test_ps_knots_of_the_wrong_length_or_range_stop(load_fixture) -> None:
    """mgcv stops on a supplied vector that is neither a range nor ``k + 4`` long, and on a range that does
    not include the data; so does hgam, in the engine and in ``gam()``."""
    fx = load_fixture("gam_binomial_cloglog_ps_knots_full_reml")
    data = _columns(fx["data"])
    with pytest.raises(HgamValidationError, match="there should be 12 supplied knots"):
        ps_knots(data["x"], 8, np.arange(8, dtype=np.float64))
    with pytest.raises(HgamValidationError, match="knot range does not include data"):
        ps_knots(data["x"], 8, np.array([1.0, 10.5]))
    for bad in ([0.0, 5.0, 10.0], list(range(8))):
        with pytest.raises(HgamValidationError, match="there should be 12 supplied knots"):
            gam(fx["formula"].replace("'", '"'), data, FAMILY, weights="n", method="REML", knots={"x": bad})
    with pytest.raises(HgamValidationError, match="knot range does not include data"):
        gam(fx["formula"].replace("'", '"'), data, FAMILY, weights="n", method="REML", knots={"x": [1, 10.5]})


def test_ps_knots_with_an_inner_range_short_of_the_data_stop() -> None:
    """``spline.des`` stops when ``x`` lies outside the inner knots of a full vector; so does hgam."""
    x = np.linspace(0.0, 10.0, 50)
    knots = np.linspace(-2.0, 11.0, 12)  # inner range [knots[3], knots[8]] = [1.545..., 7.454...]
    with pytest.raises(HgamValidationError, match="inner knot range"):
        ps_basis(x, 8, knots)


def test_unsorted_ps_knots_are_refused() -> None:
    """``spline.des`` sorts a full knot vector, but mgcv keeps ``object$knots`` unsorted for prediction; not
    measured, so hgam refuses it by name rather than build either basis."""
    knots = np.array([-3.3, -2.1, -1, -0.05, 1.8, 3.9, 5.2, 7.4, 10.05, 11.2, 12.5, 13.6])
    with pytest.raises(HgamNotImplementedError, match="unsorted supplied knots"):
        ps_basis(np.linspace(0.0, 10.0, 50), 8, knots[::-1].copy())


def test_ps_basis_warns_when_a_basis_function_has_no_data() -> None:
    """mgcv warns "there is *no* information about some basis coefficients" when a column of X sums
    to zero."""
    x = np.r_[np.linspace(0.0, 1.0, 20), 5.0]
    knots = np.array([-3.0, -2, -1, 0, 1, 2, 3, 4, 5, 10, 11, 12])
    with pytest.warns(UserWarning, match=r"\*no\* information"):
        ps_basis(x, 8, knots)
