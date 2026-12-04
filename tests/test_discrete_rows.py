"""The distinct-row reduction of the compact design (0.2 slice 3c, step 3a; Jonathan's option (c) on PR #93).

hgam's own step, not mgcv's: ``CompactDesign.cross_products`` and ``CompactDesign.xb`` work on the distinct
rows of the index columns the design refers to (``distinct_rows``), with ``w`` and ``w z`` summed over the
data rows sharing one and ``X beta`` gathered back. Held to the same design on every data row
(``rows=None``) and to the dense design's products at 1e-12 relative (summation order only), on the large
frame with whole-year ages and policy years (``benchmarks/xwx_paths.py --integer``), where rows repeat; and
the whole fit, on the 4000-row large frame repeated three times, against the fit on every data row."""

import dataclasses
import importlib.util
from pathlib import Path

import numpy as np
import pytest

import hgam.frontend.discrete_design as discrete_design
from hgam.errors import HgamValidationError
from hgam.frontend.api import Factor
from hgam.frontend.discrete_design import DistinctRows, distinct_rows

GATE = 1e-12
N = 20_000

_spec = importlib.util.spec_from_file_location(
    "xwx_paths", Path(__file__).resolve().parent.parent / "benchmarks" / "xwx_paths.py"
)
assert _spec is not None and _spec.loader is not None
xwx_paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(xwx_paths)


def _rel(x, y) -> float:
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    assert x.shape == y.shape
    return float(np.max(np.abs(x - y)) / np.max(np.abs(y)))


@pytest.fixture(scope="module")
def integer_design():
    return xwx_paths.design(N, integer=True)


def test_distinct_rows_rebuild_the_index(integer_design):
    cd = integer_design
    rows = cd.rows
    assert isinstance(rows, DistinctRows)
    cols = sorted({c for a, b in cd.ks for c in range(int(a), int(b))})
    assert np.array_equal(cd.k[rows.first][rows.inverse][:, cols], cd.k[:, cols])
    assert np.unique(cd.k[:, cols], axis=0).shape[0] == rows.size
    assert rows.size < 0.95 * N, "whole-year ages and policy years repeat rows (0.904 of rows distinct)"
    # The packed-key route and the column-by-column route find the same rows.
    by_rows = np.unique(cd.k[:, cols], axis=0, return_inverse=True)[1].reshape(-1)
    assert np.array_equal(np.unique(rows.inverse), np.arange(rows.size))
    assert np.array_equal(by_rows, rows.inverse)


def test_distinct_rows_without_a_packed_key():
    rng = np.random.default_rng(3)
    k = rng.integers(0, 3, size=(500, 3)).astype(np.intp)
    k[:, 1] *= 2**40  # three columns whose ranges overflow an int64 key
    k[:, 2] *= 2**30
    rows = distinct_rows(k, np.array([[0, 1], [1, 2], [2, 3]]))
    assert np.array_equal(k[rows.first][rows.inverse], k)
    assert rows.size == np.unique(k, axis=0).shape[0]


def test_reduced_cross_products_and_xb_are_the_full_ones(integer_design, margin):
    cd = integer_design
    full = dataclasses.replace(cd, rows=None)
    rng = np.random.default_rng(1)
    w, wz = rng.uniform(0.5, 2.0, N), rng.normal(size=N)
    beta = rng.normal(size=cd.width)
    xx, xy = cd.cross_products(w, wz)
    xx_full, xy_full = full.cross_products(w, wz)
    x = full.dense_rows(0, N)
    diffs = {
        "X'WX vs every data row": _rel(xx, xx_full),
        "X'Wz vs every data row": _rel(xy, xy_full),
        "X'WX vs dense design": _rel(xx, (x * w[:, None]).T @ x),
        "X'Wz vs dense design": _rel(xy, x.T @ wz),
        "X beta vs every data row": _rel(cd.xb(beta), full.xb(beta)),
        "X beta vs dense design": _rel(cd.xb(beta), x @ beta),
    }
    for what, diff in diffs.items():
        margin("distinct rows", f"{what}, max rel", diff, "1e-12 rel", "integer large frame, n = 2e4")
    assert max(diffs.values()) < GATE


def test_reduced_products_leave_out_drop(integer_design):
    cd = integer_design
    drop = np.array([3, 40])
    reduced, full = dataclasses.replace(cd, drop=drop), dataclasses.replace(cd, drop=drop, rows=None)
    w = np.linspace(0.5, 2.0, N)
    assert reduced.width == cd.width - 2
    assert _rel(reduced.cross_products(w, w)[0], full.cross_products(w, w)[0]) < GATE
    beta = np.linspace(-1.0, 1.0, reduced.width)
    assert _rel(reduced.xb(beta), full.xb(beta)) < GATE


def test_stale_rows_are_refused(integer_design):
    with pytest.raises(HgamValidationError, match="rows maps"):
        dataclasses.replace(integer_design, k=integer_design.k[:100])


def test_the_fit_on_distinct_rows_is_the_fit_on_every_row(margin):
    """The whole fit with the reduction against the fit with ``rows`` left unset (every data row), on the
    4000-row large frame repeated three times, so every distinct row stands for three data rows."""
    one = xwx_paths.large_frame.frame(4000)
    data = {
        name: Factor(np.tile(np.asarray(col.values), 3), levels=col.levels)
        if isinstance(col, Factor)
        else np.tile(col, 3)
        for name, col in one.items()
    }
    reduced = xwx_paths.large_frame.fit(data)
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(discrete_design, "distinct_rows", lambda k, ks: None)
        full = xwx_paths.large_frame.fit(data)
    eta = float(np.max(np.abs(np.asarray(reduced.eta) - np.asarray(full.eta))))
    edf = max(abs(reduced.edf_per_term[t] - full.edf_per_term[t]) for t in full.edf_per_term)
    margin("distinct rows", "fit eta vs every data row, max abs", eta, "1e-5 abs", "large frame 4000 x 3")
    margin("distinct rows", "fit edf vs every data row, max abs", edf, "1e-3 abs", "large frame 4000 x 3")
    assert reduced.converged and full.converged
    # The two routes' products agree to 1e-15 (above), but fREML is flat along the smoothing parameters of
    # terms penalised almost to zero, and the outer search amplifies that rounding there: measured, log sp
    # moved by up to 0.29 where log sp > 7 and by less than 1e-4 everywhere else. So the moderate
    # smoothing parameters are held tight, and eta and edf at 1e-5 and 1e-3 (10 to 20 times the measured
    # 6.3e-7 and 4.1e-5, for other BLAS; key-result gates 1e-3 and 0.05), as on PR #92.
    moderate = np.asarray(full.log_lambda) < 5.0
    lsp = float(np.max(np.abs(np.asarray(reduced.log_lambda) - np.asarray(full.log_lambda))[moderate]))
    margin(
        "distinct rows", "fit log sp (log sp < 5) vs every data row", lsp, "1e-3 abs", "large frame 4000 x 3"
    )
    assert moderate.sum() >= 5
    assert lsp < 1e-3
    assert eta < 1e-5
    assert edf < 1e-3
