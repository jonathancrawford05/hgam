"""Supplied knots on the thin-plate regression spline, ``gam(..., knots={"x": ...})`` with
``s(x, bs="tp")`` or ``bs="ts"``, held to mgcv (``make_fixtures.R`` section 48).

mgcv counterpart: the knot branch of ``smooth.construct.tp.smooth.spec`` (smooth.r) and of ``tprs_setup``
(tprs.c), mgcv 1.9-4: ``knots[[term]] - shift`` (``shift = mean(x)`` of the data) replace the unique data
values as the points the eigen-basis is built on (``Xd_strip`` drops ties); the design is ``tps_g``'s
``[E(x, knots), T(x)] UZ`` at every data row. With exactly ``k`` distinct knots the eigen step is skipped
(``pure_knot``, 48b; ``Z`` by mgcv's ``QT``). ``smoothCon`` handles ``by=`` after the constructor, so a tp
smooth with a numeric or factor ``by`` takes the same knots (48d); ``ts`` is tp with a shrunk penalty (48c).
hgam: :func:`hgam.engine.gam_basis_tp.tp_construct` (``knots=``), through ``tp_basis`` and ``tp_term_basis``.

Gates (``docs/PRIORITIES.md``): the basis up to its eigenvector gauge (as ``tests/test_tp_fit.py``), the
shift and the unique shifted knots ``Xu`` 1e-8 relative (deterministic pieces); structure exact; eta 1e-3
absolute; se of eta 1% relative; per-term edf 0.05 absolute or 1%, whichever is larger; the same on new data.
"""

import numpy as np
import pytest

from hgam.engine.gam_basis_cr import absorb_sum_to_zero_constraint
from hgam.engine.gam_basis_tp import tp_basis
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
FAMILY = 'binomial(link="cloglog")'
CASES: dict[str, dict] = {}
for _stem in (
    "tp_knots_many",  # 48a: 20 uneven knots, some outside the data, one tie
    "tp_knots_exact",  # 48b: exactly k = 8 knots (pure_knot)
    "ts_knots_many",  # 48c: 48a's knots on bs="ts"
    "tp_by_numeric_knots_many",  # 48d: numeric by (section 31's data)
    "tp_by_factor_knots_many",  # 48d: factor by
):
    CASES[f"gam_binomial_cloglog_{_stem}_reml"] = {"method": "REML"}
    CASES[f"bam_discrete_binomial_cloglog_{_stem}"] = {"method": "fREML", "discrete": True}
# 48e: no knots, but exactly k = 8 distinct data values, which also takes tprs_setup's pure_knot branch
CASES["gam_binomial_cloglog_tp_eight_values_reml"] = {"method": "REML"}
CASES["bam_discrete_binomial_cloglog_tp_eight_values"] = {"method": "fREML", "discrete": True}


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for name in rows[0]:
        values = [r[name] for r in rows]
        out[name] = np.asarray(values) if isinstance(values[0], str) else np.asarray(values, dtype=np.float64)
    return out


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


@pytest.mark.parametrize(
    "name", ["smoothcon_tp_k8_knots_many", "smoothcon_tp_k8_knots_exact", "smoothcon_tp_k8_eight_values"]
)
def test_tp_basis_at_supplied_knots_matches_smoothcon(name: str, load_fixture, margin) -> None:
    """48a/48b: smoothCon's absorbed X and S at supplied knots, up to the eigenvector gauge; its shift and
    unique shifted knots ``Xu`` element-wise. 48e: the same with no knots and exactly k distinct data values
    (``pure_knot`` entered from the data)."""
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    x_ref = np.asarray(fx["X"], dtype=np.float64)
    s_ref = np.asarray(fx["S"], dtype=np.float64)
    knots_in = fx.get("knots_in")
    design, s, state = tp_basis(
        x, fx["k"], knots=None if knots_in is None else np.asarray(knots_in, dtype=np.float64)
    )
    design_c, s_c = absorb_sum_to_zero_constraint(design, s)
    assert design_c.shape == x_ref.shape == (x.size, fx["k"] - 1)
    t, *_ = np.linalg.lstsq(design_c, x_ref, rcond=None)
    assert np.linalg.matrix_rank(t) == fx["k"] - 1
    errors = {
        "design, in mgcv's basis": float(np.max(np.abs(design_c @ t - x_ref)) / np.max(np.abs(x_ref))),
        "penalty, in mgcv's basis": float(np.max(np.abs(t.T @ s_c @ t - s_ref)) / np.max(np.abs(s_ref))),
        "shift": _rel(np.array([state.shift]), np.asarray(fx["tp_shift"], dtype=np.float64)),
        "Xu (unique shifted knots)": _rel(state.xu, np.asarray(fx["tp_xu"], dtype=np.float64)),
    }
    for quantity, err in errors.items():
        margin("tp knots basis", quantity + ", rel", err, "1e-8 relative", name)
    for quantity, err in errors.items():
        assert err < DETERMINISTIC_RTOL, quantity


@pytest.mark.parametrize("name", list(CASES))
def test_tp_knots_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    data = _columns(fx["data"])
    fit = gam(
        fx["formula"].replace("'", '"'),
        data,
        FAMILY,
        weights="n",
        knots={"x": fx["knots_in"]} if "knots_in" in fx else None,
        **CASES[name],
    )
    assert fit.converged
    labels = fx["labels"]
    assert list(fit.smooth_labels) == labels
    assert fit.coef.size == fx["n_coef"] == fx["rank"]
    assert not fit.pivoted_columns
    assert list(fit.coefficient_names) == fx["coef_names"]
    assert len(fit.lambda_) == len(fx["sp"])
    tp_state = next(st.tp for st in fit.term_states if st.tp is not None)
    shift_err = _rel(np.array([tp_state.shift]), np.asarray(fx["tp_shift"], dtype=np.float64))
    xu_err = _rel(tp_state.xu, np.asarray(fx["tp_xu"], dtype=np.float64))

    eta, se = fit.predict(data, se_fit=True)
    eta_err = float(np.max(np.abs(eta - np.asarray(fx["eta"]))))
    se_err = float(np.max(np.abs(se / np.asarray(fx["se"]) - 1.0)))
    ref_edf = np.asarray(fx["edf"], dtype=np.float64)
    got_edf = np.array([fit.edf_per_term[label] for label in labels])
    edf_ratio = float(np.max(np.abs(got_edf - ref_edf) / np.maximum(0.05, 0.01 * ref_edf)))
    eta_new, se_new = fit.predict(_columns(fx["newdata"]), se_fit=True)
    eta_new_err = float(np.max(np.abs(eta_new - np.asarray(fx["fit_new"]))))
    se_new_err = float(np.max(np.abs(se_new / np.asarray(fx["se_new"]) - 1.0)))

    margin("tp knots", "shift, rel", shift_err, "1e-8 relative", name)
    margin("tp knots", "Xu, rel", xu_err, "1e-8 relative", name)
    margin("tp knots", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("tp knots", "se, max rel", se_err, "1e-2 rel", name)
    margin("tp knots", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("tp knots predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("tp knots predict", "se, max rel", se_new_err, "1e-2 rel", name)
    assert shift_err < DETERMINISTIC_RTOL
    assert xu_err < DETERMINISTIC_RTOL
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def test_tp_knots_that_mgcv_ignores_are_refused(load_fixture) -> None:
    """mgcv drops supplied knots with a warning when there are more than data rows, and ``tprs_setup``
    silently builds on the data when there are fewer than ``k``; hgam refuses both rather than ignore
    ``knots=``."""
    fx = load_fixture("gam_binomial_cloglog_tp_knots_many_reml")
    data = _columns(fx["data"])
    x = np.linspace(0.0, 10.0, 30)
    with pytest.raises(HgamNotImplementedError, match="more knots than data"):
        tp_basis(x, 8, knots=np.linspace(0.0, 10.0, 31))
    with pytest.raises(HgamNotImplementedError, match="silently builds on the data"):
        tp_basis(x, 8, knots=np.linspace(0.0, 10.0, 7))
    with pytest.raises(HgamNotImplementedError, match="silently builds on the data"):
        gam(
            fx["formula"].replace("'", '"'), data, FAMILY, weights="n", method="REML", knots={"x": [1.0, 5.0]}
        )


def test_tp_knots_with_fewer_distinct_values_than_k_stop() -> None:
    """``tprs_setup`` stops when the knots, ties dropped, are fewer than ``k``; so does hgam."""
    knots = np.r_[np.linspace(0.0, 10.0, 7), 10.0]
    with pytest.raises(HgamValidationError, match="fewer unique covariate combinations"):
        tp_basis(np.linspace(0.0, 10.0, 30), 8, knots=knots)


def test_supplied_knots_lift_the_max_knots_refusal() -> None:
    """With knots supplied mgcv does not subsample (``nk > 0``), so the ``max.knots`` refusal does not
    apply."""
    x = np.linspace(0.0, 10.0, 2500)
    design, _, state = tp_basis(x, 8, knots=np.linspace(0.0, 10.0, 25))
    assert design.shape == (2500, 8)
    assert state.xu.size == 25
