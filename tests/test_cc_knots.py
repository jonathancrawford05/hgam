"""Supplied knots on the cyclic cubic spline, ``gam(..., knots={"x": ...})`` with ``s(x, bs="cc")``, held to
mgcv (``make_fixtures.R`` section 46).

mgcv counterpart: the knot branch of ``smooth.construct.cc.smooth.spec`` (smooth.r, mgcv 1.9-4):
``k <- knots[[object$term]]``; two values are a range, placed with the data by ``place.knots(c(k, x), nk)``;
otherwise the vector is used as it is, and a length other than ``nk`` stops. In ``bam(discrete = TRUE)``
``gam.setup`` builds the smooth on ``discrete.mf``'s ``mf0``, so the range is placed with its (binned) values.
``smoothCon`` handles ``by=`` after the constructor, so a cc smooth with a numeric or factor ``by`` takes the
same knots (46c). hgam: :func:`hgam.engine.gam_basis_cc.cc_knots`, through ``cc_basis(knots=)`` and
``cc_term_basis``.

Gates (``docs/PRIORITIES.md``): knots, X and S 1e-8 relative (deterministic pieces); structure exact; eta 1e-3
absolute; se of eta 1% relative; per-term edf 0.05 absolute or 1%, whichever is larger; the same on new data.
The knots each fit used are a deterministic piece (1e-8 against mgcv's ``xp``).
"""

import numpy as np
import pytest

from hgam.engine.gam_basis_cc import cc_basis, cc_knots
from hgam.engine.gam_basis_cr import absorb_sum_to_zero_constraint
from hgam.errors import HgamValidationError
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
FAMILY = 'binomial(link="cloglog")'
CASES = {
    # 46a: knots = list(x = c(-0.5, 10.5)), a range wider than the data
    "gam_binomial_cloglog_cc_knots_range_reml": {"method": "REML"},
    "bam_discrete_binomial_cloglog_cc_knots_range": {"method": "fREML", "discrete": True},
    # 46b: a full vector of k = 8 knots
    "gam_binomial_cloglog_cc_knots_full_reml": {"method": "REML"},
    "bam_discrete_binomial_cloglog_cc_knots_full": {"method": "fREML", "discrete": True},
}
# 46c: the same knots with by= (section 31's data): p ~ s(x, bs="cc", by=z2, k=8) + s(z, bs="cr", k=6) and
# p ~ g + s(x, bs="cc", by=g, k=8)
for _by in ("numeric", "factor"):
    for _tag in ("range", "full"):
        CASES[f"gam_binomial_cloglog_cc_by_{_by}_knots_{_tag}_reml"] = {"method": "REML"}
        CASES[f"bam_discrete_binomial_cloglog_cc_by_{_by}_knots_{_tag}"] = {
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
def test_cc_basis_at_supplied_knots_matches_smoothcon(tag: str, load_fixture, margin) -> None:
    """46a/46b: smoothCon's knots, absorbed X and S at supplied knots, element-wise."""
    name = f"smoothcon_cc_k8_knots_{tag}"
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    design, s, knots, _ = cc_basis(x, fx["k"], np.asarray(fx["knots_in"], dtype=np.float64))
    design_c, s_c = absorb_sum_to_zero_constraint(design, s)
    errors = {
        "knots": _rel(knots, np.asarray(fx["knots"], dtype=np.float64)),
        "X absorbed": _rel(design_c, np.asarray(fx["X"], dtype=np.float64)),
        "S absorbed": _rel(s_c, np.asarray(fx["S"], dtype=np.float64)),
    }
    for quantity, err in errors.items():
        margin("cc knots basis", quantity + ", rel", err, "1e-8 relative", name)
    for quantity, err in errors.items():
        assert err < DETERMINISTIC_RTOL, quantity


@pytest.mark.parametrize("name", list(CASES))
def test_cc_knots_meets_the_gates(name: str, load_fixture, margin) -> None:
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
    cc_state = next(st for st in fit.term_states if st.term.basis == "cc")
    knots_err = _rel(np.asarray(cc_state.knots[0]), np.asarray(fx["cc_knots"], dtype=np.float64))

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))

    margin("cc knots", "knots used, rel", knots_err, "1e-8 relative", name)
    margin("cc knots", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("cc knots", "se, max rel", se_err, "1e-2 rel", name)
    margin("cc knots", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("cc knots predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("cc knots predict", "se, max rel", se_new_err, "1e-2 rel", name)
    assert knots_err < DETERMINISTIC_RTOL
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def test_cc_knots_of_the_wrong_length_stop(load_fixture) -> None:
    """mgcv stops on a supplied vector that is neither a range nor k long; so does hgam, in the engine and in
    ``gam()``."""
    fx = load_fixture("gam_binomial_cloglog_cc_knots_full_reml")
    data = _columns(fx["data"])
    with pytest.raises(HgamValidationError, match="!= k"):
        cc_knots(data["x"], 8, np.array([0.0, 5.0, 10.0]))
    with pytest.raises(HgamValidationError, match="cc smooth"):
        gam(
            fx["formula"].replace("'", '"'),
            data,
            FAMILY,
            weights="n",
            method="REML",
            knots={"x": [0.0, 5.0, 10.0]},
        )
