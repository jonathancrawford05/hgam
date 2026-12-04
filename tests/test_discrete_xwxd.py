"""``xwxd`` and ``xwyd``, X'WX and X'Wy from a discrete fit's compact design, held to ``mgcv:::XWXd`` and
``mgcv:::XWyd`` (misc.r, discrete.c).

``make_fixtures.R`` section 53 calls both on section 52's inputs. 53a: the exit fit's compact design with
b14's final working weights and working response; a two-column y; a symmetric term subset (``lt = rt``);
X'Wy over ``lt``. 53b: the te / factor-by design (Householder constraint ``qc = 1``, three marginals, mgcv's
``drop``); X'Wy over ``lt`` with ``drop``. Gate: deterministic pieces, 1e-8 relative. Both are also held on
hgam's own compact design (``compact_design``), and to hgam's dense ``X'WX`` / ``X'Wz``
(``bam_fitd._weighted_cross_products``) at the exit fit's last P-IRLS step."""

import dataclasses

import numpy as np
import pytest
from test_discrete_design import _load
from test_discrete_ops import HGAM_FORMULA, _drop, _inputs

import hgam
import hgam.frontend.api as api
import hgam.frontend.bam_fit as bam_fit
import hgam.frontend.bam_fitd as bam_fitd
from hgam.engine.discrete_ops import xbd, xwxd, xwyd, zb, ztb
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.api import Factor
from hgam.frontend.discrete_design import compact_design

GATE = 1e-8
CASES = [("xwxd_exit_formula", "xbd_exit_formula"), ("xwxd_te_factor_by", "xbd_te_factor_by")]


def _rel(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape
    return float(np.max(np.abs(x - y)) / np.max(np.abs(y)))


def _design(load_fixture, design: str) -> tuple[dict, list[np.ndarray]]:
    a = _inputs(load_fixture(design))
    return a, a.pop("lpip")


@pytest.mark.parametrize(("name", "design"), CASES)
def test_xwxd_and_xwyd_meet_the_gate(name, design, load_fixture, margin):
    ref = load_fixture(name)
    a, lpip = _design(load_fixture, design)
    drop = _drop(load_fixture(design))
    w, y = np.asarray(ref["w"]), np.asarray(ref["y"])

    diff = _rel(xwxd(w=w, drop=drop, **a), ref["xwx"])
    margin("xwxd", "X'WX, max rel", diff, "1e-8 rel", name)
    assert diff < GATE
    diff_y = _rel(xwyd(w=w, y=y, drop=drop, **a), ref["xwy"])
    margin("xwyd", "X'Wy, max rel", diff_y, "1e-8 rel", name)
    assert diff_y < GATE

    lt = [t - 1 for t in ref["lt"]]
    # lt = rt: the symmetric block of the selected terms, in lt's order (XWXd1) ...
    diff_lt = _rel(xwxd(w=w, lt=lt, rt=lt, **a), ref["xwx_lt"])
    margin("xwxd", "X'WX over lt = rt, max rel", diff_lt, "1e-8 rel", name)
    assert diff_lt < GATE
    # ... which lt alone gives, as misc.r documents (mgcv's own lt-only call is not recorded; see section 53).
    np.testing.assert_array_equal(xwxd(w=w, lt=lt, **a), xwxd(w=w, lt=lt, rt=lt, **a))
    # X'Wy over lt, with drop re-based through lpip where the design has one.
    diff_ylt = _rel(xwyd(w=w, y=y, drop=drop, lt=lt, lpip=lpip, **a), ref["xwy_lt"])
    margin("xwyd", "X'Wy over lt, max rel", diff_ylt, "1e-8 rel", name)
    assert diff_ylt < GATE


def test_xwyd_with_a_matrix_y(load_fixture, margin):
    name = "xwxd_exit_formula"
    ref = load_fixture(name)
    a, _ = _design(load_fixture, "xbd_exit_formula")
    out = xwyd(w=np.asarray(ref["w"]), y=np.asarray(ref["y_matrix"]), **a)
    assert out.shape == (len(ref["xwy"]), 2)
    diff = _rel(out, ref["xwy_matrix"])
    margin("xwyd", "X'WY (two columns), max rel", diff, "1e-8 rel", name)
    assert diff < GATE


def test_xwxd_reaches_every_branch(load_fixture):
    """The fixtures reach qc = -1, 0 and 1, a three-marginal tensor, mgcv's drop, and both of XWXijs's
    general accumulations: dense Wbar (n > m_i m_j: the factor margins) and sparse (the cr margins)."""
    small, exit_ref = load_fixture("xbd_te_factor_by"), load_fixture("xbd_exit_formula")
    assert {*small["qc"], *exit_ref["qc"]} == {-1, 0, 1} and max(small["dt"]) == 3 and small["drop"]
    rows = [len(m) for m in exit_ref["Xd"]]
    n = len(exit_ref["kd"])
    assert min(rows) ** 2 < n < max(rows) ** 2


@pytest.fixture(scope="module")
def exit_fit_steps():
    """The exit fit through ``hgam.bam`` on the dense path (``bam_fit.DENSE_REFERENCE`` set), with
    the model and data it received and the dense design, weights and ``w z`` of its last ``X'WX`` / ``X'Wz``
    (``_weighted_cross_products``), and the fit."""
    ref, rows = _load("xbd_exit_formula"), _load("bam_discrete_exit_formula")
    data: dict[str, object] = {}
    for name in rows["data"][0]:
        if name == "p":
            continue
        values = [r[name] for r in rows["data"]]
        data[name] = (
            Factor(values, ref["levels"][name]) if name in ref["levels"] else np.asarray(values, float)
        )
    seen: dict[str, object] = {}
    fit_engine, cross = api.fit_engine_bam, bam_fitd._weighted_cross_products

    def capture_fit(model, arrays, y):
        seen.update(model=model, data=arrays, y=y)
        return fit_engine(model, arrays, y)

    def capture_cross(x, w, wz, *args, **kwargs):
        xx, xy = cross(x, w, wz, *args, **kwargs)
        seen.update(x=x, w=w.copy(), wz=wz.copy(), xx=xx.copy(), xy=xy.copy())
        return xx, xy

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(api, "fit_engine_bam", capture_fit)
        mp.setattr(bam_fitd, "_weighted_cross_products", capture_cross)
        mp.setattr(bam_fit, "DENSE_REFERENCE", True)
        seen["fit"] = hgam.bam(
            HGAM_FORMULA,
            data=data,
            family="binomial",
            link="cloglog",
            weights="ExposCnt",
            knots=rows["knots"],
            discrete=True,
            select=True,
        )
    return seen


def test_xwxd_on_hgams_compact_design(exit_fit_steps, load_fixture, margin):
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    a = {"X": cd.X, "k": cd.k, "ks": cd.ks, "ts": cd.ts, "dt": cd.dt, "v": cd.v, "qc": cd.qc}

    # mgcv's weights and response on hgam's design give mgcv's XWXd and XWyd ...
    ref = load_fixture("xwxd_exit_formula")
    w, y = np.asarray(ref["w"]), np.asarray(ref["y"])
    diff = _rel(xwxd(w=w, **a), ref["xwx"])
    margin("xwxd", "X'WX on hgam's compact design, max rel", diff, "1e-8 rel", "xwxd_exit_formula")
    assert diff < GATE
    diff_y = _rel(xwyd(w=w, y=y, **a), ref["xwy"])
    margin("xwyd", "X'Wy on hgam's compact design, max rel", diff_y, "1e-8 rel", "xwxd_exit_formula")
    assert diff_y < GATE

    # ... and hgam's own last-step weights give what bam_fitd forms from the dense design.
    diff_d = _rel(xwxd(w=seen["w"], **a), seen["xx"])
    margin("xwxd", "vs hgam dense X'WX, max rel", diff_d, "1e-8 rel", "xwxd_exit_formula")
    assert diff_d < GATE
    diff_dy = _rel(xwyd(w=np.ones_like(seen["w"]), y=seen["wz"], **a), seen["xy"])
    margin("xwyd", "vs hgam dense X'Wz, max rel", diff_dy, "1e-8 rel", "xwxd_exit_formula")
    assert diff_dy < GATE


def test_xwxd_pair_cache_does_not_change_the_result(exit_fit_steps, load_fixture, margin):
    """The index-pair cache (hgam's, 0.2 slice 3c step 2) depends on ``k`` only: kept across calls with
    different weights, each call still meets mgcv's XWXd and equals the call without it."""
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    a = {"X": cd.X, "k": cd.k, "ks": cd.ks, "ts": cd.ts, "dt": cd.dt, "v": cd.v, "qc": cd.qc}
    ref = load_fixture("xwxd_exit_formula")
    cache: dict = {}
    diff = _rel(xwxd(w=np.asarray(ref["w"]), cache=cache, **a), ref["xwx"])
    assert cache, "the exit design reaches the sparse accumulation, so a pair structure is cached"
    again = xwxd(w=seen["w"], cache=cache, **a)
    assert np.array_equal(again, xwxd(w=seen["w"], **a))
    margin("xwxd", "with the pair cache, max rel", diff, "1e-8 rel", "xwxd_exit_formula")
    assert diff < GATE

    # The cache is tied to its k: another index matrix of the same shape (rows reordered) is refused,
    # since the cached pair structure would give a wrong X'WX (PR #93 review, af3befe nit 1).
    other = dict(a, k=cd.k[::-1].copy())
    with pytest.raises(HgamValidationError, match="another index matrix"):
        xwxd(w=seen["w"], cache=cache, **other)


# The chunked dense products differ from _weighted_cross_products only in summation order (0.2 slice 3c,
# step 1a): held at 1e-12 relative, well inside the deterministic-pieces gate.
CHUNK_GATE = 1e-12


def test_dense_rows_are_the_dense_design(exit_fit_steps, margin):
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    x = np.asarray(seen["x"])
    assert cd.width == x.shape[1]
    diff = _rel(cd.dense_rows(0, cd.k.shape[0]), x)
    margin("dense_rows", "vs hgam dense design, max rel", diff, "1e-12 rel", "xwxd_exit_formula")
    assert diff < CHUNK_GATE
    np.testing.assert_array_equal(cd.dense_rows(5, 17), cd.dense_rows(0, cd.k.shape[0])[5:17])


@pytest.mark.parametrize("block_rows", [None, 97, 1])
def test_chunked_cross_products_are_the_dense_ones(exit_fit_steps, block_rows, margin):
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    if block_rows == 1:
        # One row per block: the extreme summation order, on a prefix to keep the test quick.
        n = 300
        cd = dataclasses.replace(cd, k=cd.k[:n], rows=None)  # every data row, one per block
        x = np.asarray(seen["x"])[:n]
        w, wz = seen["w"][:n], seen["wz"][:n]
        xx_ref, xy_ref = bam_fitd._weighted_cross_products(x, w, wz)
    else:
        w, wz, xx_ref, xy_ref = seen["w"], seen["wz"], seen["xx"], seen["xy"]
    xx, xy = cd.cross_products(w, wz, block_rows=block_rows)
    diff, diff_y = _rel(xx, xx_ref), _rel(xy, xy_ref)
    label = f"block_rows={block_rows}"
    margin("cross_products", f"X'WX vs dense, max rel ({label})", diff, "1e-12 rel", "xwxd_exit_formula")
    margin("cross_products", f"X'Wz vs dense, max rel ({label})", diff_y, "1e-12 rel", "xwxd_exit_formula")
    assert diff < CHUNK_GATE
    assert diff_y < CHUNK_GATE


def test_chunked_cross_products_leave_out_drop(exit_fit_steps):
    """``drop`` (the columns hgam's rank pivot removes) is left out of the rows, X'WX and X'Wz, and Xbd
    inserts zeros there, so ``dense_rows @ beta`` is ``xb(beta)``."""
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    drop = np.array([3, 40, cd.n_coef - 1])
    keep = np.setdiff1d(np.arange(cd.n_coef), drop)
    cdd = dataclasses.replace(cd, drop=drop)
    x = np.asarray(seen["x"])
    assert cdd.width == keep.size
    xx, xy = cdd.cross_products(seen["w"], seen["wz"], block_rows=211)
    assert _rel(xx, seen["xx"][np.ix_(keep, keep)]) < CHUNK_GATE
    assert _rel(xy, seen["xy"][keep]) < CHUNK_GATE
    beta = np.random.default_rng(3).normal(size=keep.size)
    np.testing.assert_allclose(cdd.dense_rows(0, cd.k.shape[0]) @ beta, x[:, keep] @ beta, rtol=1e-12)
    np.testing.assert_allclose(cdd.xb(beta), x[:, keep] @ beta, rtol=1e-10, atol=1e-12)


def test_chunked_cross_products_check_their_inputs(exit_fit_steps):
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    with pytest.raises(HgamValidationError, match="cross_products"):
        cd.cross_products(seen["w"][:-1], seen["wz"])


def test_the_fit_on_the_compact_design_is_the_dense_fit(exit_fit_steps, margin):
    """``fit_engine_bam`` now forms X'WX / X'Wz by the chunked products; the fitted model is the dense path's
    up to rounding."""
    seen = exit_fit_steps
    dense = seen["fit"]
    called: list[bool] = []
    chunked = bam_fitd.CompactDesign.cross_products

    def spy(self, *args, **kwargs):
        called.append(True)
        return chunked(self, *args, **kwargs)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fitd.CompactDesign, "cross_products", spy)
        fit = api.fit_engine_bam(seen["model"], seen["data"], seen["y"])
    assert called
    diff_eta = _rel(fit.eta, dense.eta)
    diff_coef = _rel(fit.coef, dense.coef)
    assert fit.edf_per_term.keys() == dense.edf_per_term.keys()
    diff_edf = max(abs(fit.edf_per_term[t] - dense.edf_per_term[t]) for t in dense.edf_per_term)
    margin("bam_fitd", "compact vs dense eta, max rel", diff_eta, "1e-8 rel", "bam_discrete_exit_formula")
    # Reported, not gated: coefficients are not a key result, and with select=True some directions are weakly
    # identified, so rounding moves them more than eta (1e-8 to 4e-8 relative when this test was written).
    margin("bam_fitd", "compact vs dense coef, max rel", diff_coef, "reported", "bam_discrete_exit_formula")
    margin("bam_fitd", "compact vs dense edf, max abs", diff_edf, "1e-6 abs", "bam_discrete_exit_formula")
    assert diff_eta < 1e-8
    assert diff_edf < 1e-6
    assert fit.n_iterations == dense.n_iterations


def test_a_rank_pivoted_fit_on_the_compact_design_is_the_dense_fit(margin):
    """A factor main effect beside its sz smooth (ADR-256): hgam's rank pivot removes two columns, which the
    compact design carries as ``drop``; the fit equals the dense path's up to rounding."""
    rng = np.random.default_rng(8)
    n = 600
    x, f = rng.uniform(0.0, 1.0, n), rng.choice(["a", "b", "c"], n)
    size = rng.integers(20, 60, n)
    eta = -2.0 + np.sin(3.0 * x) + (f == "b") * 0.5 * x
    data = {
        "x": x,
        "f": Factor(list(f), ["a", "b", "c"]),
        "p": rng.binomial(size, 1.0 / (1.0 + np.exp(-eta))) / size,
        "n": size.astype(float),
    }
    formula = 'p ~ f + s(x, bs="cr", k=6) + s(f, x, bs="sz", k=6, xt=list(bs="cr"))'
    drops: list[object] = []
    fitd = bam_fit.bam_fitd

    def spy(*args, **kwargs):
        drops.append(kwargs["compact"] and kwargs["compact"].drop)
        return fitd(*args, **kwargs)

    def fit():
        with pytest.warns(UserWarning, match="redundant direction"):
            return hgam.bam(formula, data=data, family="binomial", weights="n", discrete=True)

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(bam_fit, "bam_fitd", spy)
        compact = fit()
        mp.setattr(bam_fit, "DENSE_REFERENCE", True)
        dense = fit()
    assert len(drops) == 2 and drops[1] is None
    np.testing.assert_array_equal(drops[0], compact.pivoted_columns)
    assert len(compact.pivoted_columns) == 2
    diff = _rel(compact.eta, dense.eta)
    margin("bam_fitd", "compact (with drop) vs dense eta, max rel", diff, "1e-8 rel", "synthetic")
    assert diff < 1e-8


def test_xwxd_with_n_row_marginals_is_the_dense_product():
    """XWXijs's first branch (two single-matrix terms stored with n rows, so no index reduction) is not
    reached by mgcv's discretised fixtures; it is held to the dense product of the same design."""
    rng = np.random.default_rng(53)
    n = 40
    X = [np.ones((1, 1)), rng.normal(size=(n, 3)), rng.normal(size=(n, 2)), rng.normal(size=(7, 4))]
    k = np.column_stack([np.zeros(n), rng.permutation(n), np.arange(n), rng.integers(0, 7, n)]).astype(
        np.intp
    )
    a = {"X": X, "k": k, "ks": np.column_stack([np.arange(4), np.arange(1, 5)]), "ts": [0, 1, 2, 3],
         "dt": [1, 1, 1, 1], "v": [np.zeros(0)] * 4, "qc": [0, 0, 0, 0]}  # fmt: skip
    dense = xbd(beta=np.eye(10), **a)
    w, y = rng.uniform(0.5, 2.0, n), rng.normal(size=n)
    np.testing.assert_allclose(xwxd(w=w, **a), (dense * w[:, None]).T @ dense, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(xwyd(w=w, y=y, **a), dense.T @ (w * y), rtol=1e-13, atol=1e-13)


def test_ztb_is_the_transpose_of_zb():
    rng = np.random.default_rng(1)
    u = rng.normal(size=6)
    v_hh = np.sqrt(2.0) * u / np.linalg.norm(u)
    cases = [
        (v_hh, 1, 6, 5),
        (np.array([1.0, 3.0, 2.0]), -1, 6, 4),
        (np.array([2.0, 3.0, 2.0, 8.0]), -1, 12, 4),
    ]
    for v, qc, p, q in cases:
        Z = np.column_stack([zb(e, v, qc, p) for e in np.eye(q)])
        np.testing.assert_allclose(ztb(np.eye(p), v, qc, p), Z.T, rtol=0, atol=1e-15)
        b = rng.normal(size=p)
        np.testing.assert_allclose(ztb(b, v, qc, p), Z.T @ b, rtol=0, atol=1e-14)


def test_xwxd_refusals_name_what_is_missing(load_fixture):
    ref = load_fixture("xbd_te_factor_by")
    a, lpip = _design(load_fixture, "xbd_te_factor_by")
    drop = _drop(ref)
    n = a["k"].shape[0]
    w = np.ones(n)
    with pytest.raises(HgamNotImplementedError, match="drop together with lt"):
        xwxd(w=w, drop=drop, lt=[0, 2], **a)
    with pytest.raises(HgamNotImplementedError, match="rt different from lt"):
        xwxd(w=w, lt=[0, 2], rt=[0, 3], **a)
    ks = a["ks"].copy()
    ks[0, 1] += 1
    with pytest.raises(HgamNotImplementedError, match="summation convention"):
        xwxd(w=w, **{**a, "ks": ks})
    sparse = pytest.importorskip("scipy.sparse")
    with pytest.raises(HgamNotImplementedError, match="sXWXd"):
        xwyd(w=w, y=w, **{**a, "X": [sparse.csc_matrix(a["X"][0]), *a["X"][1:]]})
    with pytest.raises(HgamValidationError, match="lt selects no term"):
        xwxd(w=w, lt=[], **a)
    with pytest.raises(HgamValidationError, match="outside"):
        xwyd(w=w, y=w, lt=[len(a["ts"])], **a)
    with pytest.raises(HgamValidationError, match="needs lpip"):
        xwyd(w=w, y=w, drop=drop, lt=[0, 2], **a)
    with pytest.raises(HgamValidationError, match="data rows"):
        xwxd(w=w[:-1], **a)
    # PR #86 review nit: xbd with an empty lt is a validation error, not a bare NumPy one.
    with pytest.raises(HgamValidationError, match="lt selects no term"):
        xbd(beta=ref["beta"], drop=drop, lt=[], lpip=lpip, **a)
