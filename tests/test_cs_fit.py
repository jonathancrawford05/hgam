"""The shrinkage cubic regression spline, ``s(x, bs="cs")``, held to mgcv (``make_fixtures.R`` section 33).

mgcv counterpart: ``smooth.construct.cs.smooth.spec`` (smooth.r), mgcv 1.9-4, which sets ``attr(object,
"shrink") <- .1`` and calls ``smooth.construct.cr.smooth.spec``: ``eigen(S, symmetric = TRUE)`` of crspl's
penalty, the two null eigenvalues set to 0.1 and then 0.01 times the smallest positive one, before
``smoothCon``'s ``scale.penalty``; ``null.space.dim`` 0, rank ``k``. Prediction is
``Predict.matrix.cr.smooth``. hgam: :func:`hgam.engine.gam_basis_cr.cs_shrink_penalty`, through
``TermSpec(basis="cr", shrink=CS_SHRINK)``.

The two null eigenvalues get different values, so the shrunk penalty depends on which null eigenvector LAPACK
returns first; two eigenvalues near 1e-15 decide it, and a 1e-15 relative change in the knots flips it (23 of
40 perturbations in hgam). hgam's default knots give local mgcv's order on 33a; the fixture's knots, 4e-15 off
them, give the other. The basis test checks what does not depend on that order (the cr part, the shrinkage's
subspace and eigenvalues, smoothCon's scaling and constraint on mgcv's own S) and that hgam's S is mgcv's in
one of the two orders. ``gam()`` still refuses ``bs="cs"`` (question on the pull request,
``docs/DEFERRED.md``); the fit tests lift that one refusal (``_accept_cs``) and hold the fit to the gates of
``docs/PRIORITIES.md``: structure exact; eta 1e-3 absolute; per-term edf 0.05 absolute or 1%, whichever is
larger; se of eta 1% relative, on the data and on new data. Measured in R with the pair swapped (``csswap``):
33b-33d still meet every gate (eta 3.3e-4, se 3.7e-4, edf 4.4e-2 of the gate), so the order CI's LAPACK picks
cannot fail them. 33e records the order dependence on a linear truth, where it exceeds the eta gate."""

import numpy as np
import pytest

from hgam.engine.gam_basis_cr import (
    CS_SHRINK,
    _cr_basis_raw,
    _r_norm_inf,
    _r_norm_one,
    cs_shrink_penalty,
    sum_to_zero_null_space,
)
from hgam.engine.gam_term_spec import TermSpec
from hgam.errors import HgamNotImplementedError
from hgam.frontend import formula
from hgam.frontend.api import gam

DETERMINISTIC_RTOL = 1e-8
BINOMIAL = 'binomial(link="cloglog")'
CASES = {
    # 33b: p ~ s(x, bs="cs") + s(z, bs="cr", k=6), REML gam.
    "gam_binomial_cloglog_cs_reml": dict(method="REML", select=False),
    # 33c: 33b with select=TRUE (the cs term is full rank, so only the cr term gains a penalty).
    "gam_binomial_cloglog_cs_select_reml": dict(method="REML", select=True),
    # 33d: 33b as bam(method="fREML", discrete=TRUE).
    "bam_discrete_binomial_cloglog_cs": dict(method="fREML", select=False),
}


@pytest.fixture
def _accept_cs(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lift the front end's one ``bs="cs"`` refusal for this test only (the open question on the pull
    request)."""
    monkeypatch.delitem(formula._REFUSED_BASES, "cs")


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


def _swapped_cs(s_cs: np.ndarray, s_cr: np.ndarray) -> np.ndarray:
    """mgcv's shrunk S with the null pair's two values exchanged (33e's ``csswap`` constructor in
    ``make_fixtures.R``). The added part ``s_cs - s_cr`` has two distinct eigenvalues, so its eigenvectors,
    mgcv's null pair in mgcv's order, are fixed."""
    values, vectors = np.linalg.eigh(s_cs - s_cr)
    pair = vectors[:, -2:]
    return s_cr + pair @ np.diag(values[-2:][::-1]) @ pair.T


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


def test_cs_basis_matches_smoothcon(load_fixture, margin) -> None:
    """33a: the cr part, the shrinkage's subspace and values, and smoothCon's scaling and constraint applied
    to mgcv's own shrunk S are held at the deterministic gate; hgam's shrunk S is mgcv's in one of the two
    orders of the null pair."""
    name = "smoothcon_cs_k10"
    fx = load_fixture(name)
    x = np.asarray(fx["x"], dtype=np.float64)
    knots = np.asarray(fx["knots"], dtype=np.float64)
    s_cr_ref = np.asarray(fx["S_cr_raw"], dtype=np.float64)
    s_cs_ref = np.asarray(fx["S_cs_raw"], dtype=np.float64)
    design_unc, s_cr = _cr_basis_raw(x, knots)
    k = fx["k"]

    cr_err = _rel(s_cr, s_cr_ref)
    # The shrinkage adds a rank-2 matrix on S's null space with eigenvalues 0.1 and 0.01 times the smallest
    # positive one, whatever the order.
    lam = np.sort(np.linalg.eigvalsh(s_cr_ref))[::-1]
    added = np.sort(np.linalg.eigvalsh(s_cs_ref - s_cr_ref))[::-1][:2]
    want_added = np.array([lam[k - 3] * CS_SHRINK, lam[k - 3] * CS_SHRINK**2])
    added_err = float(np.max(np.abs(added / want_added - 1.0)))
    null_basis = np.column_stack([np.ones(k), knots])
    added_s = s_cs_ref - s_cr_ref
    leak_rel = _rel(null_basis @ np.linalg.pinv(null_basis) @ added_s, added_s)

    # smoothCon's scale.penalty and the colMeans constraint, applied to mgcv's own shrunk S.
    z = sum_to_zero_null_space(design_unc)
    scale = _r_norm_one(s_cs_ref) / _r_norm_inf(design_unc) ** 2
    s_abs = z.T @ (s_cs_ref / scale) @ z
    x_err = _rel(design_unc @ z, np.asarray(fx["X"], dtype=np.float64))
    s_abs_err = _rel(s_abs, np.asarray(fx["S"], dtype=np.float64))

    s_cs = cs_shrink_penalty(s_cr, CS_SHRINK)
    same_order = _rel(s_cs, s_cs_ref)
    other_order = _rel(s_cs, _swapped_cs(s_cs_ref, s_cr_ref))
    margin("cs basis (33a)", "cr penalty, rel", cr_err, "1e-8 relative", name)
    margin("cs basis (33a)", "shrinkage eigenvalues, rel", added_err, "1e-8 relative", name)
    margin("cs basis (33a)", "shrinkage outside null space, rel", leak_rel, "1e-8 relative", name)
    margin("cs basis (33a)", "X absorbed, rel", x_err, "1e-8 relative", name)
    margin("cs basis (33a)", "S absorbed from mgcv's S, rel", s_abs_err, "1e-8 relative", name)
    margin("cs basis (33a)", "shrunk S, mgcv's order (reported)", same_order, "not gated", name)
    margin("cs basis (33a)", "shrunk S, swapped order (reported)", other_order, "not gated", name)
    assert cr_err < DETERMINISTIC_RTOL
    assert added_err < DETERMINISTIC_RTOL
    assert leak_rel < DETERMINISTIC_RTOL
    assert x_err < DETERMINISTIC_RTOL
    assert s_abs_err < DETERMINISTIC_RTOL
    assert min(same_order, other_order) < DETERMINISTIC_RTOL
    assert fx["null_space_dim"] == 0
    # smoothCon reports the rank after absorbing the constraint (k - 1); the unconstrained shrunk S has rank
    # k.
    assert fx["rank"] + 1 == k
    assert np.linalg.matrix_rank(s_cs) == k


@pytest.mark.usefixtures("_accept_cs")
@pytest.mark.parametrize("name", list(CASES))
def test_cs_fit_meets_the_gates(name: str, load_fixture, margin) -> None:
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

    margin("cs fit", "eta, max abs", eta_err, "1e-3 abs", name)
    margin("cs fit", "se, max rel", se_err, "1e-2 rel", name)
    margin("cs fit", "edf, fraction of gate", edf_ratio, "0.05 abs or 1%", name)
    margin("cs predict", "eta, max abs", eta_new_err, "1e-3 abs", name)
    margin("cs predict", "se, max rel", se_new_err, "1e-2 rel", name)
    margin("cs fit", "sp, max rel (reported)", sp_rel, "not gated", name)
    assert eta_err < 1e-3
    assert se_err < 1e-2
    assert edf_ratio <= 1.0, (got_edf, ref_edf)
    assert eta_new_err < 1e-3
    assert se_new_err < 1e-2
    cs_term = next(t for t in fit.model.terms if t.label == "s(x)")
    assert cs_term.basis == "cr" and cs_term.shrink == CS_SHRINK


@pytest.mark.usefixtures("_accept_cs")
def test_cs_select_adds_no_penalty_to_the_cs_term(load_fixture) -> None:
    """33c: smoothCon's ``null.space.penalty`` finds no unpenalised space in a cs term, so ``select=TRUE``
    adds
    one penalty (the cr term's), as in mgcv (three sp in all)."""
    fx = load_fixture("gam_binomial_cloglog_cs_select_reml")
    fit = _fit(fx, CASES["gam_binomial_cloglog_cs_select_reml"])
    assert fx["n_penalties"] == 3
    assert len(fit.lambda_) == 3


@pytest.mark.usefixtures("_accept_cs")
def test_discrete_cs_summary_meets_the_smooth_test_gates(load_fixture, margin) -> None:
    """33d: a cs term has ``null.space.dim`` 0, so ``summary`` gives it ``reTest``'s Ref.df, Chi.sq and
    p-value (gates from PR #21: Ref.df exact; Chi.sq 1% relative; p 1e-3 absolute or 1%, whichever is larger).
    The cr term has a null space (``testStat``, not ported) and stays ``None``."""
    name = "bam_discrete_binomial_cloglog_cs"
    fx = load_fixture(name)
    fit = _fit(fx, CASES[name])
    table = np.asarray(fx["s_table"], dtype=np.float64)
    cs_row, cr_row = fit.summary().smooths
    assert cs_row.null_space_dim == 0
    assert cs_row.ref_df == int(round(table[0, 1]))
    chi_err = abs(cs_row.chi_sq / table[0, 2] - 1.0)
    p_err = abs(cs_row.p_value - table[0, 3])
    margin("cs discrete summary", "Chi.sq, rel", chi_err, "1e-2 rel", name)
    margin("cs discrete summary", "p-value, abs", p_err, "1e-3 abs or 1%", name)
    assert chi_err < 1e-2
    assert p_err <= max(1e-3, 0.01 * table[0, 3])
    assert cr_row.chi_sq is None and cr_row.p_value is None


@pytest.mark.usefixtures("_accept_cs")
def test_the_null_pair_order_moves_a_linear_fit_past_the_eta_gate(load_fixture, margin) -> None:
    """33e, recorded for ``docs/DEFERRED.md``: on a linear truth in x, mgcv's own fit moves by more than the
    eta gate when the null pair's order is swapped, so which order LAPACK returns decides agreement. hgam
    meets the gate against the mgcv fit in the same order as its own (reported against both)."""
    name = "gam_binomial_cloglog_cs_linear_reml"
    fx = load_fixture(name)
    fit = _fit(fx, dict(method="REML", select=False))
    eta_ref = np.asarray(fx["eta"], dtype=np.float64)
    eta_swap = np.asarray(fx["eta_swapped"], dtype=np.float64)
    eta = fit.predict(_columns(fx["data"]))
    mgcv_shift = float(np.max(np.abs(eta_ref - eta_swap)))
    vs_default = float(np.max(np.abs(eta - eta_ref)))
    vs_swapped = float(np.max(np.abs(eta - eta_swap)))
    margin("cs order (33e)", "mgcv eta, default vs swapped", mgcv_shift, "1e-3 abs (exceeded)", name)
    margin("cs order (33e)", "hgam eta vs mgcv default (reported)", vs_default, "not gated", name)
    margin("cs order (33e)", "hgam eta vs mgcv swapped (reported)", vs_swapped, "not gated", name)
    assert mgcv_shift > 1e-3
    assert min(vs_default, vs_swapped) < 1e-3


def test_cs_is_refused_until_decided() -> None:
    """``bs="cs"`` is refused by name in ``gam()`` (the question on the pull request)."""
    rng = np.random.default_rng(33)
    x = rng.uniform(0.0, 1.0, 200)
    data = {"x": x, "y": np.sin(6.0 * x) + rng.normal(0.0, 0.1, 200)}
    with pytest.raises(HgamNotImplementedError, match="shrinkage cr"):
        gam('y ~ s(x, bs="cs")', data, "gaussian", method="REML")


@pytest.mark.usefixtures("_accept_cs")
def test_by_on_cs_is_refused() -> None:
    """``by=`` on a cs smooth is not measured, so it is refused by name, in the parser and in ``TermSpec``."""
    rng = np.random.default_rng(33)
    x = rng.uniform(0.0, 1.0, 200)
    data = {"x": x, "z": rng.uniform(0.5, 2.0, 200), "y": np.sin(6.0 * x) + rng.normal(0.0, 0.1, 200)}
    with pytest.raises(HgamNotImplementedError, match="shrinkage cubic regression"):
        gam('y ~ s(x, bs="cs", by=z)', data, "gaussian", method="REML")
    with pytest.raises(HgamNotImplementedError, match="bs='cs'"):
        TermSpec(label="s(x):z", variables=("x",), basis="cr", k=(10,), by="z", shrink=CS_SHRINK)
