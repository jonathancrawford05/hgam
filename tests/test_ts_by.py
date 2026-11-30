"""``by=`` on the shrinkage thin-plate spline, ``s(x, bs="ts", by=z)`` and ``s(x, bs="ts", by=f)``, held to
mgcv (``make_fixtures.R`` section 42).

mgcv counterparts: ``smooth.construct.ts.smooth.spec`` (smooth.r, mgcv 1.9-4) is the tp constructor with
``attr(object, "shrink") <- 0.1`` (section 32), and ``smoothCon`` handles ``by`` for it as for tp (section
31): a numeric ``by`` drops the sum-to-zero constraint and multiplies each row; a factor ``by`` keeps the
constraint on the whole design and makes one copy per level, labelled ``s(x):f<level>``. In
``bam(discrete = TRUE)`` the basis is built on ``discrete.mf``'s ``mf0`` (section 30). hgam:
``TermSpec(basis="tp", shrink=TS_SHRINK)`` with ``by`` / ``by_factor``, through
``build_python_tp_term(by=, group=)``.

Gates (``docs/PRIORITIES.md``): structure exact (labels, coefficient count, full rank, names, number of sp);
eta 1e-3 absolute; se of eta 1% relative; per-term edf 0.05 absolute or 1%, whichever is larger; the same on
new data (x outside its range included).
"""

import numpy as np
import pytest

from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import gam

FAMILY = 'binomial(link="cloglog")'
CASES = {
    # 42a: p ~ s(x, bs="ts", by=z2, k=8) + s(z, bs="cr", k=6)
    "gam_binomial_cloglog_ts_by_numeric_reml": {"method": "REML"},
    "gam_binomial_cloglog_ts_by_numeric_select_reml": {"method": "REML", "select": True},
    "bam_discrete_binomial_cloglog_ts_by_numeric": {"method": "fREML", "discrete": True},
    "bam_discrete_binomial_cloglog_ts_by_numeric_select": {
        "method": "fREML",
        "discrete": True,
        "select": True,
    },
    # 42b: p ~ g + s(x, bs="ts", by=g, k=6)
    "gam_binomial_cloglog_ts_by_factor_reml": {"method": "REML"},
    "gam_binomial_cloglog_ts_by_factor_select_reml": {"method": "REML", "select": True},
    "bam_discrete_binomial_cloglog_ts_by_factor": {"method": "fREML", "discrete": True},
    "bam_discrete_binomial_cloglog_ts_by_factor_select": {
        "method": "fREML",
        "discrete": True,
        "select": True,
    },
}


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in rows[0]:
        values = [r[name] for r in rows]
        out[name] = np.asarray(values) if isinstance(values[0], str) else np.asarray(values, dtype=np.float64)
    return out


@pytest.mark.parametrize("name", list(CASES))
def test_ts_by_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(fx["formula"].replace("'", '"'), data, FAMILY, weights="n", **CASES[name])
    assert fit.converged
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
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))
    sp_rel = float(np.max(np.abs(np.asarray(fit.lambda_) / np.asarray(fx["sp"]) - 1.0)))

    margin("ts by", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("ts by", "se, max rel", se_err, "1e-2 rel", name)
    margin("ts by", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("ts by predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("ts by predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("ts by", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def test_ts_by_keeps_the_shrunk_penalty(load_fixture) -> None:
    """The ts by smooth is full rank in its penalty (null.space.dim 0): under select=TRUE smoothCon adds no
    null-space penalty to it, so 42a with select has three sp (the ts by smooth's one and the cr smooth's
    two) and 42b three (one per level), as mgcv records; the tp by fits of section 31 have 4 and 6."""
    assert len(load_fixture("gam_binomial_cloglog_ts_by_numeric_select_reml")["sp"]) == 3
    assert len(load_fixture("gam_binomial_cloglog_tp_by_numeric_select_reml")["sp"]) == 4
    assert len(load_fixture("gam_binomial_cloglog_ts_by_factor_select_reml")["sp"]) == 3
    assert len(load_fixture("gam_binomial_cloglog_tp_by_factor_select_reml")["sp"]) == 6


def test_a_constant_numeric_by_on_ts_is_refused(load_fixture) -> None:
    """A constant by, for which smoothCon keeps the constraint, is not ported (as for tp and cr)."""
    data = _columns(load_fixture("gam_binomial_cloglog_ts_by_numeric_reml")["data"])
    data["one"] = np.ones_like(data["x"])
    with pytest.raises(HgamNotImplementedError, match="constant"):
        gam('p ~ s(x, bs="ts", by=one, k=8) + s(z, bs="cr", k=6)', data, FAMILY, weights="n", method="REML")
