"""The compiled ``XWXd`` / ``XWyd`` loops (``hgam.engine._xwxd_numba``, optional extra ``fast``), held to
``mgcv:::XWXd`` / ``mgcv:::XWyd`` (section 53) at the 1e-8 gate and to hgam's NumPy loops at 1e-12.

The comparisons with the kernel need Numba and run in CI's ``oracle-fast`` job, which installs the extra and
runs the whole suite against the pinned image's fixtures; without Numba they are skipped and the NumPy loops,
which the rest of the suite holds, are what runs."""

import dataclasses

import numpy as np
import pytest
from test_discrete_ops import _drop
from test_discrete_xwxd import CASES, CHUNK_GATE, GATE, _design, _rel
from test_discrete_xwxd import exit_fit_steps as exit_fit_steps  # noqa: F401  (a module-scoped fixture)

import hgam.engine.discrete_ops as discrete_ops
import hgam.frontend.discrete_design as discrete_design
from hgam.engine.discrete_ops import xwxd, xwyd
from hgam.errors import HgamNotImplementedError, HgamValidationError
from hgam.frontend.discrete_design import compact_design, distinct_rows

ROUTES = 1e-12
needs_numba = pytest.mark.skipif(
    not discrete_ops.KERNEL_AVAILABLE, reason="Numba (extra 'fast') not installed"
)


def _products(a: dict, lpip, ref: dict, drop) -> dict[str, np.ndarray]:
    w, y = np.asarray(ref["w"]), np.asarray(ref["y"])
    lt = [t - 1 for t in ref["lt"]]
    out = {
        "xwx": xwxd(w=w, drop=drop, **a),
        "xwy": xwyd(w=w, y=y, drop=drop, **a),
        "xwx_lt": xwxd(w=w, lt=lt, rt=lt, **a),
        "xwy_lt": xwyd(w=w, y=y, drop=drop, lt=lt, lpip=lpip, **a),
    }
    if "y_matrix" in ref:
        out["xwy_matrix"] = xwyd(w=w, y=np.asarray(ref["y_matrix"]), **a)
    return out


@needs_numba
@pytest.mark.parametrize(("name", "design"), CASES)
def test_the_kernel_meets_the_gate_and_is_the_numpy_path(name, design, load_fixture, margin, monkeypatch):
    ref = load_fixture(name)
    a, lpip = _design(load_fixture, design)
    drop = _drop(load_fixture(design))
    monkeypatch.setattr(discrete_ops, "USE_KERNEL", True)
    fast = _products(a, lpip, ref, drop)
    monkeypatch.setattr(discrete_ops, "USE_KERNEL", False)
    slow = _products(a, lpip, ref, drop)
    for key, value in fast.items():
        diff = _rel(value, ref[key])
        margin("xwxd kernel", f"{key}, max rel", diff, "1e-8 rel", name)
        assert diff < GATE, key
        assert _rel(value, slow[key]) < ROUTES, key


@needs_numba
def test_each_kernel_block_is_the_numpy_block(load_fixture):
    """Every term pair of section 53a's exit design that the kernel touches, block by block: ``XWXijs``'s
    diagonal ``wb``, dense ``Wbar`` (factor margins) and sparse ``Wbar`` (cr margins) each match the NumPy
    path at 1e-12."""
    a, _ = _design(load_fixture, "xbd_exit_formula")
    w = np.asarray(load_fixture("xwxd_exit_formula")["w"])
    Xs, k, ks, _, _, _ = discrete_ops._check_compact(
        "t", a["X"], a["k"], a["ks"], a["ts"], a["dt"], a["v"], a["qc"]
    )
    ts, dt, n = a["ts"], a["dt"], k.shape[0]
    seen = set()
    for i in range(len(ts)):
        for j in range(i, len(ts)):
            mi, mj = Xs[ts[i] + dt[i] - 1].shape[0], Xs[ts[j] + dt[j] - 1].shape[0]
            if dt[i] == dt[j] == 1 and Xs[ts[i]].shape[0] == Xs[ts[j]].shape[0] == n:
                continue
            blocks = []
            for kernel in (True, False):
                blocks.append(discrete_ops._xwx_ij(Xs, k, ks, ts, dt, w, i, j, {}, {}, kernel))
            np.testing.assert_allclose(blocks[0], blocks[1], rtol=0, atol=ROUTES * np.abs(blocks[1]).max())
            seen.add("diag" if i == j else ("dense" if n > mi * mj else "sparse"))
    assert seen == {"diag", "dense", "sparse"}


def test_the_kernel_without_numba_is_refused(load_fixture, monkeypatch):
    a, _ = _design(load_fixture, "xbd_exit_formula")
    w = np.asarray(load_fixture("xwxd_exit_formula")["w"])
    monkeypatch.setattr(discrete_ops, "_kernel", None)
    monkeypatch.setattr(discrete_ops, "USE_KERNEL", True)
    with pytest.raises(HgamNotImplementedError, match="extra 'fast'"):
        xwxd(w=w, **a)
    with pytest.raises(HgamNotImplementedError, match="extra 'fast'"):
        xwyd(w=w, y=w, **a)


@needs_numba
@pytest.mark.parametrize("variant", ["all rows", "distinct rows", "drop"])
def test_the_fit_takes_the_kernel_and_it_is_the_dense_product(exit_fit_steps, variant, margin, monkeypatch):
    """``CompactDesign.cross_products`` with Numba is ``XWXd`` / ``XWyd`` on the compact design: the exit
    fit's last dense ``X'WX`` / ``X'Wz`` at 1e-12, on every data row, on the distinct rows and with
    ``drop``."""
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    keep = np.arange(cd.n_coef)
    if variant == "all rows":
        cd = dataclasses.replace(cd, rows=None)
    elif variant == "distinct rows":
        cd = dataclasses.replace(cd, rows=distinct_rows(cd.k, cd.ks))
    else:
        drop = np.array([3, 40, cd.n_coef - 1])
        keep = np.setdiff1d(keep, drop)
        cd = dataclasses.replace(cd, drop=drop)
    calls: list[str] = []
    real = discrete_design.xwxd
    monkeypatch.setattr(discrete_design, "xwxd", lambda *a, **kw: calls.append("xwxd") or real(*a, **kw))
    monkeypatch.setattr(discrete_ops, "USE_KERNEL", True)
    xx, xy = cd.cross_products(seen["w"], seen["wz"])
    assert calls == ["xwxd"]
    diff = _rel(xx, seen["xx"][np.ix_(keep, keep)])
    diff_y = _rel(xy, seen["xy"][keep])
    margin(
        "cross_products",
        f"X'WX by the kernel vs dense, max rel ({variant})",
        diff,
        "1e-12 rel",
        "xwxd_exit_formula",
    )
    margin(
        "cross_products",
        f"X'Wz by the kernel vs dense, max rel ({variant})",
        diff_y,
        "1e-12 rel",
        "xwxd_exit_formula",
    )
    assert diff < CHUNK_GATE
    assert diff_y < CHUNK_GATE


def test_the_cache_holds_lead_columns_and_is_tied_to_the_marginals(load_fixture):
    """The cache now keeps each term's lead columns, which depend on the marginals as well as ``k``: kept
    across calls, ``xwxd`` and ``xwyd`` give the result without it, and other marginals are refused."""
    a, _ = _design(load_fixture, "xbd_exit_formula")
    ref = load_fixture("xwxd_exit_formula")
    w, y = np.asarray(ref["w"]), np.asarray(ref["y"])
    cache: dict = {}
    for _ in range(2):  # the second call takes the cached lead columns and the identity check
        assert np.array_equal(xwxd(w=w, cache=cache, **a), xwxd(w=w, **a))
        assert np.array_equal(xwyd(w=w, y=y, cache=cache, **a), xwyd(w=w, y=y, **a))
    assert cache["leads"]
    other = dict(a, X=[np.asarray(M, dtype=np.float64) * 2.0 for M in a["X"]])
    with pytest.raises(HgamValidationError, match="other marginals"):
        xwxd(w=w, cache=cache, **other)
    with pytest.raises(HgamValidationError, match="other marginals"):
        xwyd(w=w, y=y, cache=cache, **other)
