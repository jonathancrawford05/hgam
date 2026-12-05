"""The compiled ``XWXd`` / ``XWyd`` loops (:mod:`hgam.engine._xwxd_numba`, 0.2 slice 3c, step 3b).

``xwxd`` and ``xwyd`` take them when Numba (the optional extra ``fast``) is installed. Held to ``mgcv:::XWXd``
and ``mgcv:::XWyd`` on ``make_fixtures.R`` section 53 at the deterministic-pieces gate (1e-8 relative), and to
the NumPy loops at 1e-12: both sum over the data rows in data order, so they differ only in BLAS rounding.
The loops' logic is held without Numba too, as plain Python on the same fixtures; the compiled cases, and the
fit through the kernel, need Numba and are skipped without it (CI's ``fast`` job installs it).
"""

import dataclasses
import types

import numpy as np
import pytest
from test_discrete_ops import HGAM_FORMULA, _drop, _inputs
from test_discrete_xwxd import (
    CASES,
    GATE,
    _rel,
    exit_fit_steps,  # noqa: F401  (a module-scoped fixture)
)

import hgam
import hgam.engine.discrete_ops as discrete_ops
from hgam.engine import _xwxd_numba
from hgam.engine.discrete_ops import xwxd, xwyd
from hgam.errors import HgamValidationError
from hgam.frontend.api import Factor
from hgam.frontend.discrete_design import compact_design, distinct_rows

PATH_GATE = 1e-12

# The uncompiled loops, as a stand-in for the module: the same functions Numba compiles.
PLAIN = types.SimpleNamespace(
    acc_diag=_xwxd_numba._acc_diag,
    acc_dense=_xwxd_numba._acc_dense,
    acc_sparse=_xwxd_numba._acc_sparse,
    sparse_mult=_xwxd_numba._sparse_mult,
    acc_xty=_xwxd_numba._acc_xty,
)


def _both(name, design, load_fixture, kernel):
    """``(X'WX, X'Wy)`` with mgcv's w and y on the fixture design, by ``kernel`` and by the NumPy loops."""
    ref = load_fixture(name)
    a = _inputs(load_fixture(design))
    a.pop("lpip")
    drop = _drop(load_fixture(design))
    w, y = np.asarray(ref["w"]), np.asarray(ref["y_matrix"] if "y_matrix" in ref else ref["y"])
    out = {}
    for label, kern in (("kernel", kernel), ("numpy", None)):
        with pytest.MonkeyPatch.context() as mp:
            mp.setattr(discrete_ops, "_KERNEL", kern)
            out[label] = (xwxd(w=w, drop=drop, **a), xwyd(w=w, y=y, drop=drop, **a))
    return ref, out


@pytest.mark.parametrize(("name", "design"), CASES)
def test_plain_loops_are_the_numpy_path(name, design, load_fixture, margin):
    """The loops' logic, uncompiled: mgcv's X'WX within the gate and the NumPy path within 1e-12."""
    ref, out = _both(name, design, load_fixture, PLAIN)
    xx, xy = out["kernel"]
    assert _rel(xx, out["numpy"][0]) < PATH_GATE
    assert _rel(xy, out["numpy"][1]) < PATH_GATE
    diff = _rel(xx, ref["xwx"])
    margin("xwxd (loops)", "X'WX, max rel", diff, "1e-8 rel", name)
    assert diff < GATE


@pytest.mark.skipif(not _xwxd_numba.AVAILABLE, reason="needs Numba (the extra 'fast')")
@pytest.mark.parametrize(("name", "design"), CASES)
def test_compiled_kernel_meets_the_gate_and_the_numpy_path(name, design, load_fixture, margin):
    assert discrete_ops._KERNEL is _xwxd_numba, "with Numba installed xwxd takes the kernel by default"
    ref, out = _both(name, design, load_fixture, _xwxd_numba)
    xx, xy = out["kernel"]
    diff_path = max(_rel(xx, out["numpy"][0]), _rel(xy, out["numpy"][1]))
    margin("xwxd (kernel)", "vs NumPy loops, max rel", diff_path, "1e-12 rel", name)
    assert diff_path < PATH_GATE
    diff = _rel(xx, ref["xwx"])
    margin("xwxd (kernel)", "X'WX, max rel", diff, "1e-8 rel", name)
    assert diff < GATE
    if "xwy_matrix" in ref:
        diff_y = _rel(xy, ref["xwy_matrix"])
        margin("xwyd (kernel)", "X'WY (two columns), max rel", diff_y, "1e-8 rel", name)
        assert diff_y < GATE


@pytest.mark.skipif(not _xwxd_numba.AVAILABLE, reason="needs Numba (the extra 'fast')")
@pytest.mark.parametrize("drop", [None, np.array([3, 40, 131])])
def test_cross_products_take_the_kernel_on_distinct_rows_only(exit_fit_steps, drop, margin):  # noqa: F811
    """``CompactDesign.cross_products`` takes xwxd / xwyd (with ``drop``) when the kernel is there and the
    distinct-row reduction is on, within 1e-12 of the chunked products; without the reduction it keeps the
    chunked products and no kernel state (Jonathan's Q1 answer on PR #96)."""
    seen = exit_fit_steps
    cd = dataclasses.replace(compact_design(seen["model"], seen["data"], seen["y"]), drop=drop)
    for rows in (None, distinct_rows(cd.k, cd.ks)):
        c = dataclasses.replace(cd, rows=rows)
        calls: list[int] = []

        def spy(*args, _calls=calls, **kwargs):
            _calls.append(1)
            return discrete_ops.xwxd(*args, **kwargs)

        with pytest.MonkeyPatch.context() as mp:
            mp.setattr("hgam.frontend.discrete_design.xwxd", spy)
            xx, xy = c.cross_products(seen["w"], seen["wz"])
            xx2, _ = c.cross_products(seen["w"] * 2.0, seen["wz"])  # the pair cache, kept between calls
        ref_xx, ref_xy = c.cross_products(seen["w"], seen["wz"], block_rows=1 << 20)  # the chunked path
        if rows is None:
            assert calls == [] and "_pair_cache" not in c.__dict__
            with pytest.MonkeyPatch.context() as mp:
                mp.setattr(discrete_ops, "_KERNEL", None)
                np.testing.assert_array_equal(
                    xx, c.cross_products(seen["w"], seen["wz"])[0]
                )  # as without Numba
            continue
        assert calls == [1, 1] and c._pair_cache
        diff = max(_rel(xx, ref_xx), _rel(xy, ref_xy))
        margin("cross_products (kernel)", "vs chunked, max rel", diff, "1e-12 rel", "xwxd_exit_formula")
        assert diff < PATH_GATE
        assert _rel(xx2, 2.0 * ref_xx) < PATH_GATE


def test_a_frozen_k_is_stamped_once(exit_fit_steps, monkeypatch):  # noqa: F811
    """The cache hashes a read-only ``k`` that owns its data once and then trusts the same object; any other
    ``k`` is hashed and checked as before (PR #96, Q1 point 2). ``CompactDesign`` passes such a ``k``."""
    seen = exit_fit_steps
    cd = compact_design(seen["model"], seen["data"], seen["y"])
    c = dataclasses.replace(cd, rows=distinct_rows(cd.k, cd.ks))
    k = c._k_rows
    assert not k.flags.writeable and k.flags.owndata
    a = {"X": c.X, "ks": c.ks, "ts": c.ts, "dt": c.dt, "v": c.v, "qc": c.qc}
    w = np.ones(k.shape[0])
    hashes: list[int] = []
    real = discrete_ops.hashlib.blake2b

    def counting(data=b"", **kwargs):
        hashes.append(len(data))
        return real(data, **kwargs)

    monkeypatch.setattr(discrete_ops.hashlib, "blake2b", counting)
    cache: dict = {}
    first = xwxd(w=w, k=k, cache=cache, **a)
    n_first = sum(1 for h in hashes if h == k.nbytes)
    np.testing.assert_array_equal(xwxd(w=w, k=k, cache=cache, **a), first)
    assert n_first == 1 and sum(1 for h in hashes if h == k.nbytes) == 1, "k hashed once"
    writable = k.copy()  # same values, not frozen: hashed again, and accepted
    xwxd(w=w, k=writable, cache=cache, **a)
    assert sum(1 for h in hashes if h == k.nbytes) == 2
    with pytest.raises(HgamValidationError, match="another index matrix"):
        xwxd(w=w, k=writable[::-1].copy(), cache=cache, **a)


@pytest.mark.skipif(not _xwxd_numba.AVAILABLE, reason="needs Numba (the extra 'fast')")
def test_the_fit_through_the_kernel_is_the_chunked_fit(load_fixture, margin):
    """The exit fit on section 14's frame repeated three times (one third distinct, so the reduction is on and
    the kernel is taken) against the same fit on the NumPy (chunked) path: the same fit up to rounding."""
    ref, rows = load_fixture("xbd_exit_formula"), load_fixture("bam_discrete_exit_formula")
    data: dict[str, object] = {}
    for name in rows["data"][0]:
        if name != "p":
            values = [r[name] for r in rows["data"]] * 3
            data[name] = (
                Factor(values, ref["levels"][name]) if name in ref["levels"] else np.asarray(values, float)
            )

    def fit():
        return hgam.bam(HGAM_FORMULA, data=data, family="binomial", link="cloglog", weights="ExposCnt",
                        knots=rows["knots"], discrete=True, select=True)  # fmt: skip

    calls: list[int] = []
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr("hgam.frontend.discrete_design.xwxd", lambda *a, **k: calls.append(1) or xwxd(*a, **k))
        kernel = fit()
    assert calls, "the reduced exit fit takes the kernel"
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(discrete_ops, "_KERNEL", None)
        chunked = fit()
    diff_eta = _rel(kernel.eta, chunked.eta)
    diff_edf = max(abs(kernel.edf_per_term[t] - chunked.edf_per_term[t]) for t in chunked.edf_per_term)
    label = "section 14 frame x 3"
    margin("bam_fitd (kernel)", "vs chunked eta, max rel", diff_eta, "reported", label)
    margin("bam_fitd (kernel)", "vs chunked edf, max abs", diff_edf, "1e-6 abs", label)
    assert kernel.converged and chunked.converged
    # Summation order through the outer search, as for the reduction itself (test_discrete_rows, 9.2e-8 abs
    # there): measured 1.0e-8 relative here; held at the bound that test uses, 1e-6 absolute.
    assert float(np.max(np.abs(np.asarray(kernel.eta) - np.asarray(chunked.eta)))) < 1e-6
    assert diff_edf < 1e-6


def test_the_loops_cache_is_tied_to_its_design(load_fixture):
    """With the loops, ``cache`` keeps their index columns and lead matrices between calls (shared by xwxd
    and xwyd), leaves the result unchanged, and refuses another design with the same ``k``."""
    ref = load_fixture("xwxd_te_factor_by")
    a = _inputs(load_fixture("xbd_te_factor_by"))
    a.pop("lpip")
    w, y = np.asarray(ref["w"]), np.asarray(ref["y"])
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(discrete_ops, "_KERNEL", PLAIN)
        cache: dict = {}
        xx, xy = xwxd(w=w, cache=cache, **a), xwyd(w=w, y=y, cache=cache, **a)
        assert cache["kernel"], "the loops' state is kept"
        np.testing.assert_array_equal(xx, xwxd(w=w, **a))
        np.testing.assert_array_equal(xy, xwyd(w=w, y=y, **a))
        np.testing.assert_array_equal(xwxd(w=2.0 * w, cache=cache, **a), xwxd(w=2.0 * w, **a))
        other = dict(a, X=[2.0 * a["X"][0], *a["X"][1:]])
        with pytest.raises(HgamValidationError, match="another design"):
            xwyd(w=w, y=y, cache=cache, **other)
