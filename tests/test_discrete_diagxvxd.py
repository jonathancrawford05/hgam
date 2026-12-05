"""``diagxvxd``, ``diag(X V X')`` from a discrete fit's compact design, held to ``mgcv:::diagXVXd`` (misc.r's
``workXVXd`` over discrete.c's ``diagXVXt``).

``make_fixtures.R`` section 56 calls it on section 52's inputs. 56a: the exit fit's compact design with
``V = vcov(b14)``, so the square root of the result is the se of b14's linear predictor; a symmetric term
subset (``lt = rt``) and a rectangular pair (``lt`` and ``rt`` differ). 56b: the te / factor-by design
(``qc = 1``, three marginals, mgcv's ``drop``) with ``V = vcov(b52)``, and ``lt = rt``. Gate: deterministic
pieces, 1e-8 relative. Also held on hgam's own compact design (``compact_design``), with and without the
distinct-row reduction, and to the dense ``rowSums((X V) * X)`` with a ``drop``."""

import dataclasses

import numpy as np
import pytest
from test_discrete_ops import _drop, _inputs
from test_discrete_xwxd import exit_fit_steps  # noqa: F401  (module-scoped fixture)

from hgam.engine.discrete_ops import diagxvxd
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.discrete_design import compact_design, distinct_rows

GATE = 1e-8
CASES = [("diagxvxd_exit_formula", "xbd_exit_formula"), ("diagxvxd_te_factor_by", "xbd_te_factor_by")]


def _rel(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape
    return float(np.max(np.abs(x - y)) / np.max(np.abs(y)))


@pytest.mark.parametrize(("name", "design"), CASES)
def test_diagxvxd_meets_the_gate(name, design, load_fixture, margin):
    ref = load_fixture(name)
    a = _inputs(load_fixture(design))
    drop = _drop(load_fixture(design))
    V = np.asarray(ref["V"], dtype=np.float64)

    d = diagxvxd(V=V, drop=drop, **a)
    assert d.shape == (a["k"].shape[0],)
    diff = _rel(d, ref["diag"])
    margin("diagxvxd", "diag(XVX'), max rel", diff, "1e-8 rel", name)
    assert diff < GATE

    lt = [t - 1 for t in ref["lt"]]
    diff_lt = _rel(diagxvxd(V=V, drop=drop, lt=lt, **a), ref["diag_lt"])
    margin("diagxvxd", "diag(XVX') over lt = rt, max rel", diff_lt, "1e-8 rel", name)
    assert diff_lt < GATE
    # lt alone stands for lt = rt, as workXVXd sets it.
    np.testing.assert_array_equal(
        diagxvxd(V=V, drop=drop, lt=lt, **a), diagxvxd(V=V, drop=drop, lt=lt, rt=lt, **a)
    )
    if "rt" in ref:
        rt = [t - 1 for t in ref["rt"]]
        diff_rt = _rel(diagxvxd(V=V, drop=drop, lt=lt, rt=rt, **a), ref["diag_lt_rt"])
        margin("diagxvxd", "diag(X_lt V X_rt'), max rel", diff_rt, "1e-8 rel", name)
        assert diff_rt < GATE


def test_diagxvxd_on_hgams_compact_design(exit_fit_steps, load_fixture, margin):  # noqa: F811
    """b14's Vp on hgam's compact design of the exit frame gives mgcv's diagXVXd. Every row of that frame is
    distinct, so the distinct-row reduction is held on the frame three times over (as ``test_discrete_rows``
    does): it gives mgcv's result at every copy, and the full rows' result up to summation order."""
    seen = exit_fit_steps
    name = "diagxvxd_exit_formula"
    ref = load_fixture(name)
    V = np.asarray(ref["V"], dtype=np.float64)
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    d_full = dataclasses.replace(cd, rows=None).diag_xvx(V)
    diff = _rel(d_full, ref["diag"])
    margin("diagxvxd", "diag(XVX') on hgam's compact design, max rel", diff, "1e-8 rel", name)
    assert diff < GATE

    k3 = np.concatenate([cd.k] * 3)
    reduced = dataclasses.replace(cd, k=k3, rows=distinct_rows(k3, cd.ks))
    assert reduced.rows is not None and reduced.rows.size == cd.k.shape[0]
    d_reduced = reduced.diag_xvx(V)
    diff_r = _rel(d_reduced, np.tile(ref["diag"], 3))
    margin("diagxvxd", "diag(XVX') on hgam's distinct rows, max rel", diff_r, "1e-8 rel", name)
    assert diff_r < GATE
    np.testing.assert_allclose(d_reduced, np.tile(d_full, 3), rtol=1e-12, atol=0.0)

    lt = [t - 1 for t in ref["lt"]]
    diff_lt = _rel(reduced.diag_xvx(V, lt=lt), np.tile(ref["diag_lt"], 3))
    margin("diagxvxd", "diag(XVX') over lt on hgam's design, max rel", diff_lt, "1e-8 rel", name)
    assert diff_lt < GATE


def test_diag_xvx_with_drop_is_the_dense_product(exit_fit_steps):  # noqa: F811
    """With a ``drop`` (hgam's rank pivot) the compact result is ``rowSums((X V) * X)`` on the dense rows
    without those columns, up to rounding."""
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    k2 = np.concatenate([cd.k] * 2)
    drop = np.array([3, 17, 40], dtype=np.intp)
    cd = dataclasses.replace(cd, k=k2, drop=drop, rows=distinct_rows(k2, cd.ks))
    x = cd.dense_rows(0, k2.shape[0])
    assert x.shape[1] == cd.width
    rng = np.random.default_rng(56)
    B = rng.standard_normal((cd.width, cd.width))
    V = B @ B.T / cd.width
    dense = np.einsum("ij,jk,ik->i", x, V, x)
    np.testing.assert_allclose(cd.diag_xvx(V), dense, rtol=1e-11, atol=0.0)


def test_diagxvxd_refuses_what_it_cannot_place(load_fixture):
    ref = load_fixture("diagxvxd_exit_formula")
    a = _inputs(load_fixture("xbd_exit_formula"))
    V = np.asarray(ref["V"], dtype=np.float64)
    nt = len(a["ts"])
    with pytest.raises(HgamValidationError, match="lt must select"):
        diagxvxd(V=V, lt=[nt], **a)
    with pytest.raises(HgamValidationError, match="coefficients"):
        diagxvxd(V=V[:-1, :-1], **a)
    with pytest.raises(HgamValidationError, match="matrix"):
        diagxvxd(V=np.diag(V), **a)
    with pytest.raises(HgamValidationError, match="square"):
        diagxvxd(V=V[:, :-1], drop=[0], **a)
    sparse = dict(a, X=[object()] + list(a["X"][1:]))
    with pytest.raises(HgamNotImplementedError, match="Sparse"):
        diagxvxd(V=V, **sparse)


@pytest.mark.parametrize("block_rows", [None, 997, 1])
def test_diag_xvx_over_every_term_is_diagxvxd_by_chunked_rows(exit_fit_steps, load_fixture, block_rows):  # noqa: F811
    """Over every term ``diag_xvx`` takes chunked dense rows (hgam's substitution); with ``lt`` naming every
    term it takes ``diagxvxd``. The two agree to rounding, with a ``drop`` and the distinct-row reduction,
    and the chunked route meets the gate against mgcv on its own."""
    seen = exit_fit_steps
    ref = load_fixture("diagxvxd_exit_formula")
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    V = np.asarray(ref["V"], dtype=np.float64)
    assert _rel(cd.diag_xvx(V, block_rows=block_rows), ref["diag"]) < GATE
    k2 = np.concatenate([cd.k] * 2)
    drop = np.array([3, 17, 40], dtype=np.intp)
    cd = dataclasses.replace(cd, k=k2, drop=drop, rows=distinct_rows(k2, cd.ks))
    rng = np.random.default_rng(57)
    B = rng.standard_normal((cd.width, cd.width))
    V = B @ B.T / cd.width
    every = list(range(len(cd.ts)))
    np.testing.assert_allclose(
        cd.diag_xvx(V, block_rows=block_rows), cd.diag_xvx(V, lt=every), rtol=1e-11, atol=0.0
    )
    with pytest.raises(HgamValidationError, match="kept columns"):
        cd.diag_xvx(V[:-1, :-1])
