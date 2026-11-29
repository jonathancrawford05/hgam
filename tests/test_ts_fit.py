"""The shrinkage thin-plate smooth, ``s(x, bs="ts")``, held to mgcv (``make_fixtures.R`` section 32).

mgcv counterpart: ``smooth.construct.ts.smooth.spec`` (smooth.r), mgcv 1.9-4, which sets
``attr(object, "shrink") <- 0.1`` and calls ``smooth.construct.tp.smooth.spec``: the penalty's null-space
eigenvalues become 0.1 times its smallest positive one, before ``smoothCon``'s ``scale.penalty``, so the term
is fully penalised (``null.space.dim`` 0, rank ``k``). Prediction is ``Predict.matrix.tprs.smooth``. hgam:
:func:`hgam.engine.gam_basis_tp.shrink_penalty`, through ``TermSpec(basis="tp", shrink=TS_SHRINK)``.

The basis is compared up to tp's eigenvector gauge (``tests/test_tp_fit.py``), at the deterministic gate (1e-8
relative): the constrained design's column space and the penalty in the basis that maps hgam's design onto
mgcv's. The shrunk penalty does not depend on the gauge's null pair (both null eigenvalues are set to one
value). Fits are gated as ``docs/PRIORITIES.md`` says: structure exact; eta 1e-3 absolute; per-term edf 0.05
absolute or 1%, whichever is larger; se of eta 1% relative, on the data and on new data (x outside its range
included).
"""

import numpy as np
import pytest

from hgam.engine.gam_basis_cr import absorb_sum_to_zero_constraint
from hgam.engine.gam_basis_tp import TS_SHRINK, tp_basis
from hgam.errors import HgamNotImplementedError
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
BINOMIAL = 'binomial(link="cloglog")'
CASES = {
    # 32b: p ~ s(x, bs="ts") + s(z, bs="cr", k=6), REML gam.
    "gam_binomial_cloglog_ts_reml": dict(method="REML", select=False),
    # 32c: 32b with select=TRUE (the ts term is full rank, so only the cr term gains a penalty).
    "gam_binomial_cloglog_ts_select_reml": dict(method="REML", select=True),
    # 32d: 32b as bam(method="fREML", discrete=TRUE).
    "bam_discrete_binomial_cloglog_ts": dict(method="fREML", select=False),
}


def _columns(rows: list[dict]) -> dict[str, np.ndarray]:
    return {name: np.asarray([r[name] for r in rows], dtype=np.float64) for name in rows[0]}


def _fit(fx: dict, case: dict):
    return gam(
        fx["formula"].replace("'", '"'),
        _columns(fx["data"]),
        BINOMIAL,
        weights="n",
        method=case["method"],
        discrete=case["method"] == "fREML",
        select=case["select"],
    )


def test_ts_basis_matches_smoothcon_up_to_its_gauge(load_fixture, margin) -> None:
    """32a: ``smoothCon(s(x, bs="ts", k=8), absorb.cons=TRUE)``: hgam's constrained design spans mgcv's column
    space and the shrunk penalty agrees in the basis mapping one onto the other; full rank, no null space."""
    fx = load_fixture("smoothcon_ts_k8")
    x = np.asarray(fx["x"], dtype=np.float64)
    x_ref = np.asarray(fx["X"], dtype=np.float64)
    s_ref = np.asarray(fx["S"], dtype=np.float64)
    design, s, _ = tp_basis(x, fx["k"], TS_SHRINK)
    design_c, s_c = absorb_sum_to_zero_constraint(design, s)
    assert design_c.shape == x_ref.shape == (x.size, fx["k"] - 1)

    t, *_ = np.linalg.lstsq(design_c, x_ref, rcond=None)
    assert np.linalg.matrix_rank(t) == fx["k"] - 1
    design_err = np.max(np.abs(design_c @ t - x_ref)) / np.max(np.abs(x_ref))
    penalty_err = np.max(np.abs(t.T @ s_c @ t - s_ref)) / np.max(np.abs(s_ref))
    margin("ts basis (32a)", "design, in mgcv's basis", design_err, "1e-8 relative", "smoothcon_ts_k8")
    margin("ts basis (32a)", "penalty, in mgcv's basis", penalty_err, "1e-8 relative", "smoothcon_ts_k8")
    assert design_err < DETERMINISTIC_RTOL
    assert penalty_err < DETERMINISTIC_RTOL
    assert fx["null_space_dim"] == 0
    assert np.linalg.matrix_rank(s_c) == fx["k"] - 1
    # smoothCon reports the unconstrained rank k (the constraint is absorbed after the rank is set).
    assert np.linalg.matrix_rank(s) == fx["rank"] + 1 == fx["k"]


@pytest.mark.parametrize("name", list(CASES))
def test_ts_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
    fx = load_fixture(name)
    fit = _fit(fx, CASES[name])
    data = _columns(fx["data"])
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

    margin("ts fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("ts fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("ts fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("ts predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("ts predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("ts fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2


def test_ts_select_adds_no_penalty_to_the_ts_term(load_fixture) -> None:
    """32c: smoothCon's ``null.space.penalty`` finds no unpenalised space in a ts term, so ``select=TRUE``
    adds one penalty (the cr term's) and the ts term keeps one, as in mgcv (three sp in all)."""
    fx = load_fixture("gam_binomial_cloglog_ts_select_reml")
    fit = _fit(fx, CASES["gam_binomial_cloglog_ts_select_reml"])
    assert fx["n_penalties"] == 3
    assert len(fit.lambda_) == 3
    ts_term = next(t for t in fit.model.terms if t.label == "s(x)")
    assert ts_term.shrink == TS_SHRINK


def test_discrete_ts_is_built_on_the_padded_frame(load_fixture, margin) -> None:
    """32d: the ts term's ``shift`` and unique values ``Xu`` are mgcv's, taken over ``discrete.mf``'s
    ``mf0``."""
    name = "bam_discrete_binomial_cloglog_ts"
    fx = load_fixture(name)
    fit = _fit(fx, CASES[name])
    state = next(s for s in fit.term_states if s.term.basis == "tp")
    assert state.term.shrink == TS_SHRINK
    want_shift = float(np.asarray(fx["tp_shift"]).reshape(-1)[0])
    shift_err = abs(state.tp.shift - want_shift) / abs(want_shift)
    want_xu = np.sort(np.asarray(fx["tp_xu"], dtype=np.float64))
    assert state.tp.xu.shape == want_xu.shape
    xu_err = float(np.max(np.abs(np.sort(state.tp.xu) - want_xu)) / np.max(np.abs(want_xu)))
    margin("ts discrete frame", "shift, rel", shift_err, "1e-8 rel", name)
    margin("ts discrete frame", "Xu, max rel", xu_err, "1e-8 rel", name)
    assert shift_err < 1e-8
    assert xu_err < 1e-8


def test_discrete_ts_summary_meets_the_smooth_test_gates(load_fixture, margin) -> None:
    """32d: a ts term has ``null.space.dim`` 0, so ``summary`` gives it ``reTest``'s Ref.df, Chi.sq and
    p-value (gates from PR #21: Ref.df exact; Chi.sq 1% relative; p 1e-3 absolute or 1%, whichever is larger).
    The cr term has a null space (``testStat``, not ported) and stays ``None``."""
    name = "bam_discrete_binomial_cloglog_ts"
    fx = load_fixture(name)
    fit = _fit(fx, CASES[name])
    table = np.asarray(fx["s_table"], dtype=np.float64)
    ts_row, cr_row = fit.summary().smooths
    assert ts_row.null_space_dim == 0
    assert ts_row.ref_df == int(round(table[0, 1]))
    chi_err = abs(ts_row.chi_sq / table[0, 2] - 1.0)
    p_err = abs(ts_row.p_value - table[0, 3])
    margin("ts discrete summary", "Chi.sq, rel", chi_err, "1e-2 rel", name)
    margin("ts discrete summary", "p-value, abs", p_err, "1e-3 abs or 1%", name)
    assert chi_err < 1e-2
    assert p_err <= max(1e-3, 0.01 * table[0, 3])
    assert cr_row.chi_sq is None and cr_row.p_value is None


def test_by_on_ts_is_refused() -> None:
    """``by=`` on a ts smooth is not measured, so it is refused by name."""
    rng = np.random.default_rng(32)
    x = rng.uniform(0.0, 1.0, 200)
    data = {"x": x, "z": rng.uniform(0.5, 2.0, 200), "y": np.sin(6.0 * x) + rng.normal(0.0, 0.1, 200)}
    with pytest.raises(HgamNotImplementedError, match="shrinkage thin-plate"):
        gam('y ~ s(x, bs="ts", by=z)', data, "gaussian", method="REML")
